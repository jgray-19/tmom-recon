"""Minimal MAD-NG driver for AC-dipole direct state tracking."""

from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from pymadng_utils.accelerators import PSB
from pymadng_utils.mad import KnobMadInterface
from pymadng_utils.mad.knob_mad_interface import resolve_knobs

if TYPE_CHECKING:
    from collections.abc import Generator, Mapping, Sequence

    from pymadng_utils.accelerators import Accelerator

N_COORD = 6
# Central-difference step of position_maps, in x/y [m] and px/py [rad].
POSITION_MAP_STEP = 1e-6


class ACDipoleTrackingError(RuntimeError):
    """Raised when MAD-NG fails to track an AC-dipole state batch.

    Attributes:
        source_element: Start of the failed tracking segment.
        target_element: End of the failed tracking segment.
        direction: ``+1`` for forward tracking, ``-1`` for backward.
        range_name: The MAD-NG range string ``"source/target"`` that was used.
        mad_logfile: Path to the MAD-NG log file, if one was configured.
        error: String representation of the underlying exception, if any.
    """

    def __init__(
        self,
        *,
        source_element: str,
        target_element: str,
        direction: int,
        range_name: str,
        mad_logfile: str | None,
        error: str | None = None,
    ) -> None:
        lines = [
            f"MAD-NG failed to track states {source_element} -> {target_element} (dir={direction})",
            f"range={range_name}",
        ]
        if mad_logfile is not None:
            lines.append(f"mad_logfile={mad_logfile}")
        if error is not None:
            lines.append(f"error={error}")
        super().__init__(" | ".join(lines))
        self.source_element = source_element
        self.target_element = target_element
        self.direction = direction
        self.range_name = range_name
        self.mad_logfile = mad_logfile
        self.error = error


class ACDipoleMadDriver(KnobMadInterface):
    """MAD-NG driver dedicated to AC-dipole state tracking.

    Wraps :class:`KnobMadInterface` to provide:

    - sequence loading and beam setup via an accelerator object,
    - BPM observation plus any additional requested elements,
    - direct particle tracking for batches of phase-space states,
    - linearised transport-map (Jacobian) computation via differential algebra.

    Args:
        accelerator: Owns sequence loading, beam parameters, and BPM patterns.
        pt: MAD-NG longitudinal energy coordinate for the tracked beam.
        observed_elements: Element name(s) to observe in addition to all BPMs.
        magnet_strengths: Additional magnet strengths applied after setup via
            :meth:`apply_strengths`. The driver never matches tunes of its own:
            the caller owns the lattice, so these are taken to already put the
            machine on its tunes at this model's ``pt``.
        install_ac_dipole_markers: Insert the before/after AC-dipole monitors and
            replace the thick AC-dipole element with a thin copy. Required for
            AC-dipole state transport; leave ``False`` for a plain model that only
            needs optics and closed orbit.
        machine_state: The state the machine was measured in, as name/value pairs,
            a ``name<TAB>value`` knobs file, or a TFS corrector table. A name is a
            MAD-X variable (a tune knob, a corrector's knob) or an element attribute
            written ``<element>.<attribute>``.
        dipole_fshift: Keep MAD-NG's dipole fringe orbit shift (``fshift``). Set
            ``False`` to compare with xsuite, which has none.
        debug: If ``True``, enables MAD-NG debug output.
        mad_logfile: If given, redirect MAD-NG stdout and stderr to this path.
        discard_mad_output: If ``True`` and *mad_logfile* is ``None``, suppress
            all MAD-NG output.
    """

    def __init__(
        self,
        *,
        accelerator: Accelerator,
        pt: float = 0.0,
        observed_elements: str | list[str] | None = None,
        magnet_strengths: Mapping[str, float] | None = None,
        install_ac_dipole_markers: bool = True,
        machine_state: Mapping[str, float] | str | Path | None = None,
        dipole_fshift: bool = True,
        debug: bool = False,
        mad_logfile: Path | None = None,
        discard_mad_output: bool = False,
    ) -> None:
        stdout, redirect_stderr = _resolve_mad_output(mad_logfile, discard_mad_output)
        super().__init__(
            accelerator=accelerator,
            stdout=stdout,
            redirect_stderr=redirect_stderr,
            debug=debug,
        )
        if isinstance(accelerator, PSB):
            self.enable_quadrupole_fringe()
        if not dipole_fshift:
            self.disable_dipole_fshift()
        self._mad_logfile = str(mad_logfile) if mad_logfile is not None else None
        self.pt = float(pt)
        if machine_state is not None:
            self.set_machine_state(machine_state)
        self.observe(self.accelerator.bpm_pattern)
        for element in _normalise_element_list(observed_elements):
            # Exact-name selection: observe() would take the name as a Lua
            # pattern, in which '.' is a wildcard that also selects neighbours.
            self.observe_element(element)
        self.acd_before: str | None = None
        self.acd_after: str | None = None
        if install_ac_dipole_markers:
            self.acd_before, self.acd_after = self.insert_acd_markers()
            self.observe_elements(
                [self.acd_before, self.acd_after, self.accelerator.ac_dipole_name],
                unobserve_first=False,
            )
        if magnet_strengths is not None:
            self.apply_strengths(magnet_strengths)

        self.twiss_elements = self.run_twiss(observe=0)

    def set_machine_state(self, state: Mapping[str, float] | str | Path) -> None:
        """Put the model in *state*: each name is an existing MAD-X variable, else an element attribute, else a new variable.

        A TFS corrector table (``.tfs``) is applied kicker by kicker, as
        :meth:`set_corrector_strengths` does.
        """
        if isinstance(state, str | Path) and str(state).lower().endswith(".tfs"):
            self.set_corrector_strengths(state)
            return
        for name, raw in resolve_knobs(state).items():
            value = float(raw)
            element, _, attribute = name.rpartition(".")
            key = repr(name.replace(".", "_"))
            target = f"loaded_sequence[('{element}'):upper()]"
            self.mad.send(
                f"if MADX.__var[{key}] ~= nil then MADX['{name}'] = {value!r} "
                f"elseif '{element}' ~= '' and {target} ~= nil and {target}['{attribute}'] ~= nil then {target}['{attribute}'] = {value!r} "
                f"else MADX['{name}'] = {value!r} end"
            )
        self.mad.send(f"{self.py_name}:send(true)")
        assert self.mad.recv(), "Failed to set machine state"

    def apply_strengths(self, strengths: Mapping[str, float]) -> None:
        """Apply magnet-strength knobs to the loaded sequence.

        Delegates to the tested pymadng-utils
        :meth:`AcceleratorMadInterface.set_magnet_strengths`, which folds
        integrated multipole knobs (``<element>.dk0l``/``dk1l``/``dk2l`` == delta
        of ``k*L``) into the element field through the deferred ``dknl`` table so
        they actually move the closed orbit / TWISS. Previously this set a raw
        ``element.dk0l`` attribute that the MAD-NG field never reads, silently
        no-op'ing every fixed-bend knob.
        """
        self.set_magnet_strengths(strengths)

    # ------------------------------------------------------------------
    # Public tracking API
    # ------------------------------------------------------------------

    def track_particles(
        self,
        source_element: str,
        target_element: str,
        states: np.ndarray,
        *,
        direction: int = 1,
    ) -> np.ndarray:
        """Track a batch of phase-space states from one element to another.

        Args:
            source_element: Lattice element name where states originate.
            target_element: Lattice element name where tracking ends.
            states: Shape ``(n, 4)`` with columns ``[x, px, y, py]``, or
                ``(n, 6)`` with ``[x, px, y, py, t, pt]``. For the 6-column
                form, ``t`` must be zero and ``pt`` must equal ``self.pt`` for
                all particles.
            direction: ``+1`` for forward tracking, ``-1`` for backward.

        Returns:
            Shape ``(n, 6)`` array ``[x, px, y, py, t, pt]`` evaluated at
            *target_element*.

        Raises:
            ACDipoleTrackingError: If MAD-NG reports that fewer particles were
                tracked than sent.
        """
        range_name, n_particles = self._setup_tracking(
            source_element, target_element, states, direction
        )
        self.mad.send(
            """
tbl, flw = track {
    sequence=loaded_sequence,
    range=range,
    X0=x0_particles,
    save=true,
    nturn=1,
    dir=direction,
    observe=1,
}
py:send(flw.tpar == flw.npar)
local id, ename = tbl.id, tbl.ename
local cols = { tbl.x, tbl.px, tbl.y, tbl.py, tbl.t, tbl.pt }
local last = {}
for i = 1, #tbl do last[id[i]] = i end
local final, endpoints, seen = MAD.matrix(flw.npar, 6), {}, {}
for p = 1, flw.npar do
    local i = last[p]
    for c = 1, 6 do final:set(p, c, cols[c][i]) end
    local name = ename[i]
    if not seen[name] then seen[name] = true; endpoints[#endpoints + 1] = name end
end
py:send(final)
py:send(endpoints, true)
"""
        )
        with self._tracking_errors(source_element, target_element, direction, range_name):
            all_tracked = self.mad.recv()
            tracked_states = np.asarray(self.mad.recv(), dtype=float)
            endpoint_names = {str(name).upper() for name in self.mad.recv()}
            _assert_all_tracked(all_tracked)

        # The last saved row per particle must be the requested target. If the
        # target is not observed, track(observe=1) emits no row there and the
        # endpoint falls back to the source element, silently returning the
        # un-transported source state. Catch that instead of returning garbage.
        if endpoint_names != {target_element.upper()}:
            raise ACDipoleTrackingError(
                source_element=source_element,
                target_element=target_element,
                direction=direction,
                range_name=range_name,
                mad_logfile=self._mad_logfile,
                error=(
                    f"endpoint rows were at {sorted(endpoint_names)}, not the "
                    f"requested target; is the target element observed?"
                ),
            )
        if tracked_states.shape != (n_particles, N_COORD):
            raise ValueError(
                f"Tracked particle batch must have shape ({n_particles}, {N_COORD}),"
                f" got {tracked_states.shape}"
            )
        return tracked_states

    def position_maps(
        self,
        source: str,
        targets: Sequence[str],
        state: np.ndarray,
        *,
        direction: int,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """``(x, y)`` of *state* tracked from *source* to each target, and their Jacobian.

        Each target is the first observed occurrence of that element within one
        turn in *direction*: tracking runs to the ring end, then once more round
        the ring, so targets beyond the ring start carry turn offset *direction*.
        The Jacobian with respect to ``(x, px, y, py)`` at *source* is a central
        difference.

        Returns:
            ``(positions (n, 2), jacobian (n, 2, 4), turn_offset (n,))``.
        """
        if direction not in (-1, 1):
            raise ValueError(f"direction must be +/- 1, got {direction}")
        probes = np.repeat(np.asarray(state, dtype=float)[None, :4], 9, axis=0)
        for k in range(4):
            probes[1 + 2 * k, k] += POSITION_MAP_STEP
            probes[2 + 2 * k, k] -= POSITION_MAP_STEP
        self.mad.send(
            """
local src, states, pt0, dir = py:recv(), py:recv(), py:recv(), py:recv()
local X0 = {}
for i = 1, states.nrow do
    X0[i] = { x=states:get(i, 1), px=states:get(i, 2), y=states:get(i, 3),
              py=states:get(i, 4), t=0, pt=pt0 }
end
local ranges = dir > 0 and { src .. "/#e", "#s/#e" } or { src .. "/#s", "#e/#s" }
local rows, names, ok = {}, {}, true
for seg = 1, 2 do
    local tbl, flw = track { sequence=loaded_sequence, range=ranges[seg], X0=X0,
                             nturn=1, dir=dir, observe=1, save=true }
    ok = ok and flw.tpar == flw.npar
    local id, ename, x, y = tbl.id, tbl.ename, tbl.x, tbl.y
    for i = 1, #tbl do
        rows[#rows + 1] = { seg, id[i], x[i], y[i] }
        names[#names + 1] = ename[i]
    end
    X0 = {}
    for i = 1, flw.npar do
        local p = flw[i]
        X0[p.id] = { x=p.x, px=p.px, y=p.y, py=p.py, t=p.t, pt=p.pt }
    end
end
local out = MAD.matrix(#rows, 4)
for i = 1, #rows do for c = 1, 4 do out:set(i, c, rows[i][c]) end end
py:send(ok)
py:send(out)
py:send(names, true)
"""
        ).send(source).send(np.ascontiguousarray(probes)).send(float(self.pt)).send(direction)
        range_name = f"{source}/<one turn>"
        with self._tracking_errors(source, ",".join(targets), direction, range_name):
            all_tracked = self.mad.recv()
            rows = np.asarray(self.mad.recv(), dtype=float)
            names = np.array([str(name).upper() for name in self.mad.recv()])
            _assert_all_tracked(all_tracked)

        positions = np.empty((len(targets), 2))
        jacobian = np.empty((len(targets), 2, 4))
        offsets = np.empty(len(targets), dtype=int)
        for i, target in enumerate(targets):
            hits = rows[names == target.upper()]
            if hits.size == 0:
                raise ValueError(f"{target} is not observed in the tracked turn from {source}")
            first = hits[hits[:, 0] == hits[:, 0].min()]
            by_id = first[np.argsort(first[:, 1])][:, 2:]
            if len(by_id) != len(probes):
                raise ValueError(f"{target}: expected {len(probes)} probe rows, got {len(by_id)}")
            positions[i] = by_id[0]
            jacobian[i] = (by_id[1::2] - by_id[2::2]).T / (2 * POSITION_MAP_STEP)
            offsets[i] = 0 if first[0, 0] == 1 else direction
        return positions, jacobian, offsets

    # Method unused, but left here for future reference in case we want to compute Jacobians via MAD-NG DA.
    #     def compute_jacobian(
    #         self,
    #         source_element: str,
    #         target_element: str,
    #         base_states: np.ndarray,
    #         direction: int = 1,
    #     ) -> np.ndarray:
    #         """Compute the 6x6 linearised transport map for each base state.

    #         Uses MAD-NG differential algebra (``damap`` with ``mo=1``) to propagate
    #         each state and extract its first-order map.

    #         Args:
    #             source_element: Lattice element name where states originate.
    #             target_element: Lattice element name where tracking ends.
    #             base_states: Shape ``(n, 4)`` or ``(n, 6)`` — same convention as
    #                 :meth:`track_particles`.
    #             direction: ``+1`` for forward, ``-1`` for backward.

    #         Returns:
    #             Shape ``(n, 6, 6)`` where ``maps[i]`` is the first-order transport
    #             map for the *i*-th base state.

    #         Raises:
    #             ACDipoleTrackingError: If MAD-NG reports that fewer particles were
    #                 tracked than sent.
    #         """
    #         range_name, n_particles = self._setup_tracking(
    #             source_element, target_element, base_states, direction
    #         )
    #         self.mad.send(
    #             """
    # x0_da = MAD.damap{nv=6, mo=1}
    # list_da = {}
    # for i, particle in ipairs(x0_particles) do
    #     list_da[i] = x0_da:copy()
    #     list_da[i]:set0(particle)
    # end

    # tbl, flw = track {
    #     sequence=loaded_sequence,
    #     range=range,
    #     X0=list_da,
    #     save=true,
    #     nturn=1,
    #     dir=direction,
    #     observe=1,
    # }
    # py:send(flw.tpar == flw.npar)
    # --end
    # """
    #         )
    #         with self._tracking_errors(source_element, target_element, direction, range_name):
    #             _assert_all_tracked(self.mad.recv())

    #         maps = np.zeros((n_particles, N_COORD, N_COORD), dtype=float)
    #         for i in range(n_particles):
    #             maps[i] = self.mad.send(f"py:send(list_da[{i + 1}]:get1())").recv()
    #         return maps

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _setup_tracking(
        self,
        source_element: str,
        target_element: str,
        states: np.ndarray,
        direction: int,
    ) -> tuple[str, int]:
        """Validate inputs and send tracking parameters to MAD-NG.

        Args:
            source_element: Lattice element name where states originate.
            target_element: Lattice element name where tracking ends.
            states: Raw state array; passed to :meth:`_validate_states`.
            direction: ``+1`` or ``-1``.

        Returns:
            A ``(range_name, n_particles)`` tuple where *range_name* is the
            MAD-NG range string ``"source/target"`` and *n_particles* is the
            number of particles sent.
        """
        if direction not in (-1, 1):
            raise ValueError(f"direction must be +/- 1, got {direction}")
        state_array = self._validate_states(states)
        range_name = f"{source_element}/{target_element}"
        if np.isnan(state_array).any():
            index = np.argwhere(np.isnan(state_array))
            raise ValueError(f"State array contains NaNs at indices {index.tolist()}")
        # One matrix instead of one dict per particle: the per-dict send
        # dominated a refresh (1.5 s of 1.7 s for 4 x 2000 particles).
        self.mad.send(
            """
range = py:recv()
local states, pt0 = py:recv(), py:recv()
x0_particles = {}
for i = 1, states.nrow do
    x0_particles[i] = {
        x=states:get(i, 1), px=states:get(i, 2), y=states:get(i, 3), py=states:get(i, 4),
        t=0, pt=pt0,
    }
end
direction = py:recv()
"""
        ).send(range_name).send(np.ascontiguousarray(state_array)).send(float(self.pt)).send(
            direction
        )
        return range_name, len(state_array)

    def _validate_states(self, states: np.ndarray) -> np.ndarray:
        """Validate and normalise a state batch to shape ``(n, 4)``.

        Args:
            states: Shape ``(n, 4)`` or ``(n, 6)``. For the 6-column form the
                longitudinal entries must satisfy ``t=0`` and ``pt=self.pt``.

        Returns:
            Shape ``(n, 4)`` transverse-only state array.

        Raises:
            ValueError: If the shape is wrong, there are no particles, or the
                longitudinal entries in a 6-column input do not match the
                expected values.
        """
        arr = np.asarray(states, dtype=float)
        if arr.ndim != 2 or arr.shape[1] not in (4, 6):
            raise ValueError(f"states must have shape (n, 4) or (n, 6), got {arr.shape}")
        if len(arr) == 0:
            raise ValueError(f"states must have at least one particle, got shape {arr.shape}")
        if arr.shape[1] == 6:
            if not np.allclose(arr[:, 4], 0.0):
                raise ValueError(f"states[:, 4] (t) must be 0.0, got {arr[:, 4]}")
            if not np.allclose(arr[:, 5], self.pt):
                raise ValueError(f"states[:, 5] (pt) must be {self.pt}, got {arr[:, 5]}")
            arr = arr[:, :4]
        return arr

    @contextmanager
    def _tracking_errors(
        self,
        source_element: str,
        target_element: str,
        direction: int,
        range_name: str,
    ) -> Generator[None, None, None]:
        """Context manager that re-raises any exception as :class:`ACDipoleTrackingError`.

        Args:
            source_element: Forwarded to :class:`ACDipoleTrackingError`.
            target_element: Forwarded to :class:`ACDipoleTrackingError`.
            direction: Forwarded to :class:`ACDipoleTrackingError`.
            range_name: Forwarded to :class:`ACDipoleTrackingError`.
        """
        try:
            yield
        except ACDipoleTrackingError:
            raise
        except Exception as exc:
            raise ACDipoleTrackingError(
                source_element=source_element,
                target_element=target_element,
                direction=direction,
                range_name=range_name,
                mad_logfile=self._mad_logfile,
                error=f"{type(exc).__name__}: {exc}",
            ) from exc


# ------------------------------------------------------------------
# Module-level helpers (no access to driver state needed)
# ------------------------------------------------------------------


def _resolve_mad_output(
    mad_logfile: Path | None, discard_mad_output: bool
) -> tuple[str | None, bool]:
    """Return the ``(stdout, redirect_stderr)`` pair for ``KnobMadInterface``.

    Args:
        mad_logfile: If not ``None``, redirect output to this file.
        discard_mad_output: If ``True`` and *mad_logfile* is ``None``, redirect
            to ``/dev/null``.

    Returns:
        A ``(stdout, redirect_stderr)`` tuple where *stdout* is a path string
        for stdout redirection (or ``None`` to keep the default) and
        *redirect_stderr* indicates whether stderr should also be redirected.
    """
    if mad_logfile is not None:
        return str(mad_logfile), True
    if discard_mad_output:
        return "/dev/null", True
    return None, False


def _normalise_element_list(elements: str | list[str] | None) -> list[str]:
    """Coerce *elements* to a plain ``list[str]``, returning ``[]`` for ``None``.

    Args:
        elements: A single element name, a list of names, or ``None``.

    Returns:
        Always a plain list; never ``None``.
    """
    if elements is None:
        return []
    if isinstance(elements, str):
        return [elements]
    return list(elements)


def _assert_all_tracked(success_flag: object) -> None:
    """Raise ``RuntimeError`` if MAD-NG did not track all particles.

    Args:
        success_flag: The value returned by ``py:send(flw.tpar == flw.npar)``
            in MAD-NG. Truthy means all particles completed tracking.

    Raises:
        RuntimeError: If *success_flag* is falsy.
    """
    if not bool(success_flag):
        raise RuntimeError("MAD-NG: fewer particles tracked than sent (flw.tpar != flw.npar)")
