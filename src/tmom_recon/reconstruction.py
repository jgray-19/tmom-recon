"""Focused all-BPM and AC-dipole momentum reconstruction workflows."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import numpy as np

from tmom_recon.acd.integration import (
    ACDipoleConfig,
    ResolvedACDipoleConfig,
    resolve_ac_dipole_config,
)
from tmom_recon.acd.reconstruction import (
    _calculate_ac_dipole_momentum,
    prepare_ac_dipole_inputs,
    reconstruct_from_prepared,
)
from tmom_recon.data.checks import validate_input
from tmom_recon.model import (
    ModelDetails,
    ResolvedModel,
    resolve_model_details,
)
from tmom_recon.optics import (
    LoadedMeasurement,
    ModelOpticsErrors,
    OpticsInput,
    load_measurement,
    resolve_optics,
)
from tmom_recon.orbit_reference import build_orbit_reference
from tmom_recon.physics.transverse import reconstruct_momenta

if TYPE_CHECKING:  # pragma: no cover - typing helpers only
    from collections.abc import Callable, Collection, Mapping

    import pandas as pd
    import tfs

    from tmom_recon.acd.madng_driver import ACDipoleMadDriver
    from tmom_recon.acd.reconstruction import PreparedACDInputs


LOGGER = logging.getLogger(__name__)

__all__ = [
    "ACDipoleConfig",
    "ACDipolePzGenerator",
    "ModelDetails",
    "ModelOpticsErrors",
    "OpticsInput",
    "PzGenerator",
    "calculate_acd_pz",
    "calculate_pz",
]


def calculate_pz(
    data: pd.DataFrame,
    model_details: ModelDetails,
    *,
    closed_orbit_at_zero: pd.DataFrame,
    orbit_mode: str,
    optics: OpticsInput = OpticsInput(),
    model_errors: ModelOpticsErrors | None = None,
    info: bool = True,
    acd: ACDipoleConfig | None = None,
    barrier_s: float | None,
) -> pd.DataFrame:
    """Reconstruct all BPM momenta from explicit model and optics inputs.

    *acd* is not an AC-dipole reconstruction -- that is
    :func:`calculate_acd_pz`. It states that *data* was taken with the AC dipole
    driving, so the neighbour-pair optics must be the **driven** optics. Free
    optics against driven data is a modelling error, not a small one: the driven
    beta beating is the whole reason the driven twiss exists. The AC dipole is
    also a localised kick the free transport does not contain, so *barrier_s*
    must still be given, exactly as for a free reconstruction.
    """
    validate_input(data)
    if acd is None:
        resolved_model = resolve_model_details(model_details)
        optics_tws = resolved_model.tws
        zero_tws = resolved_model.zero_tws
    else:
        resolved_acd = resolve_ac_dipole_config(model_details, acd)
        optics_tws = resolved_acd.optics_tws
        zero_tws = resolved_acd.closed_orbit_tws
    reference = build_orbit_reference(
        closed_orbit_at_zero, orbit_mode, zero_tws, _reference_names(data, zero_tws)
    )
    resolved_optics = _resolve(
        optics_tws,
        zero_tws,
        data,
        optics,
        model_errors,
        dpp=_dpp(model_details.accelerator, model_details.pt),
    )
    return reconstruct_momenta(
        data, resolved_optics, reference, pt=model_details.pt, info=info, barrier_s=barrier_s
    )


def calculate_acd_pz(
    data: pd.DataFrame,
    model_details: ModelDetails,
    config: ACDipoleConfig,
    *,
    closed_orbit_at_zero: pd.DataFrame,
    orbit_mode: str,
    optics: OpticsInput = OpticsInput(),
    model_errors: ModelOpticsErrors | None = None,
) -> tfs.TfsDataFrame:
    """Reconstruct the driven kick and adjacent BPM states around an AC dipole."""
    validate_input(data)
    resolved_acd = resolve_ac_dipole_config(model_details, config)
    reference = build_orbit_reference(
        closed_orbit_at_zero,
        orbit_mode,
        resolved_acd.closed_orbit_tws,
        _reference_names(data, resolved_acd.closed_orbit_tws),
    )
    resolved_optics = _resolve(
        resolved_acd.optics_tws,
        resolved_acd.closed_orbit_tws,
        data,
        optics,
        model_errors,
        dpp=_dpp(model_details.accelerator, model_details.pt),
    )
    return _calculate_acd(data, resolved_acd, reference, resolved_optics)


def _names(data: pd.DataFrame) -> list[str]:
    return [str(name) for name in data["name"].unique()]


def _reference_names(data: pd.DataFrame, zero_tws: pd.DataFrame) -> list[str]:
    model_names = {str(name).upper() for name in zero_tws.index}
    return [name for name in _names(data) if name.upper() in model_names]


def _resolve(
    tws: pd.DataFrame,
    zero_tws: pd.DataFrame,
    data: pd.DataFrame,
    optics: OpticsInput,
    model_errors: ModelOpticsErrors | None,
    measured: LoadedMeasurement | None = None,
    *,
    dpp: float = 0.0,
):
    return resolve_optics(
        optics_tws=tws,
        zero_tws=zero_tws,
        optics=optics,
        model_errors=model_errors,
        bpm_names=_names(data),
        measured=measured,
        dpp=dpp,
    )


def _dpp(accelerator, pt: float) -> float:
    """dp/p of *pt* (MAD-NG's own conversion); the model betas need it."""
    return float(accelerator.pt2dp(pt)) if pt else 0.0


def _acd_data(data: pd.DataFrame) -> pd.DataFrame:
    result = data.copy(deep=True)
    for column in ("var_x", "var_y"):
        if column not in result:
            result[column] = 1.0
    return result


def _calculate_acd(data, resolved_acd, reference, resolved_optics):
    config = resolved_acd.config
    return _calculate_ac_dipole_momentum(
        _acd_data(data),
        resolved_acd.optics_tws,
        ac_dipole_marker=config.ac_dipole_marker,
        model=resolved_acd.model,
        dpx_tune=config.driven_tunes[0],
        dpy_tune=config.driven_tunes[1],
        bpm_upstream=config.bpm_upstream,
        bpm_downstream=config.bpm_downstream,
        reject_inconsistent_state=config.reject_inconsistent_state,
        n_bpm=config.n_bpm,
        reference=reference,
        resolved_optics=resolved_optics,
    )


def remove_bpm_readout(
    data: pd.DataFrame,
    gains: Mapping[tuple[str, str], float],
    rolls: Mapping[str, float] | None = None,
) -> pd.DataFrame:
    """Invert the BPM readout ``(x, y)_read = diag(1 + g) R(theta) (x, y)``, ``R = [[c, s], [-s, c]]``.

    Divides each BPM's ``x``/``y`` by ``1 + g``, then rotates by ``-theta`` (``rolls``: BPM -> rad).
    Variances follow (``var_x`` / ``var_y`` rotate as ``c**2 v_a + s**2 v_b``; their covariance is dropped).
    BPM names come from the ``name`` column, else the index (a closed-orbit table).
    """
    out = data.copy(deep=True)
    names = (out["name"] if "name" in out else out.index.to_series()).astype(str).str.upper()
    for plane in ("x", "y"):
        factor = 1.0 + names.map(lambda n, p=plane: gains.get((p, n), 0.0)).to_numpy(float)
        out[plane] = out[plane].to_numpy(float) / factor
        if f"var_{plane}" in out:
            out[f"var_{plane}"] = out[f"var_{plane}"].to_numpy(float) / factor**2
    if rolls:
        theta = names.map(lambda n: rolls.get(n, 0.0)).to_numpy(float)
        c, s = np.cos(theta), np.sin(theta)
        x, y = out["x"].to_numpy(float), out["y"].to_numpy(float)
        out["x"], out["y"] = c * x - s * y, s * x + c * y
        if "var_x" in out and "var_y" in out:
            vx, vy = out["var_x"].to_numpy(float), out["var_y"].to_numpy(float)
            out["var_x"], out["var_y"] = c**2 * vx + s**2 * vy, s**2 * vx + c**2 * vy
    return out


class ACDipolePzGenerator:
    """Fast repeated AC-dipole reconstruction for a fixed dataset.

    Build with :meth:`ACDipolePzGenerator.build`. The measurement data,
    generated optics, generated closed orbit and BPM-window selection are
    frozen at construction; each :meth:`update` re-runs the reconstruction
    with those generated model inputs.

    Attributes:
        latest: The most recent :meth:`update` result, or ``None`` before the
            first call.
    """

    def __init__(
        self,
        *,
        prepared: PreparedACDInputs,
        resolved_acd: ResolvedACDipoleConfig,
        closed_orbit_at_zero: pd.DataFrame,
        orbit_mode: str,
        measured: LoadedMeasurement | None,
        optics: OpticsInput,
        model_errors: ModelOpticsErrors | None,
        data: pd.DataFrame | None = None,
        prepare: Callable[[pd.DataFrame], PreparedACDInputs] | None = None,
    ) -> None:
        self._data = data
        self._prepare = prepare
        self._gains_signature: tuple | None = None
        self._closed_orbit_read = closed_orbit_at_zero.copy(deep=True)  # as read, with gains
        self._prepared = prepared
        self._resolved_acd = resolved_acd
        self._optics_tws = resolved_acd.optics_tws
        self._closed_orbit_tws = resolved_acd.closed_orbit_tws
        self._closed_orbit_at_zero = closed_orbit_at_zero.copy(deep=True)
        self._orbit_mode = orbit_mode
        self._measured = measured
        self._optics = optics
        self._model_errors = model_errors
        self.latest: tfs.TfsDataFrame | None = None

    @classmethod
    def build(
        cls,
        *,
        data: pd.DataFrame,
        model_details: ModelDetails,
        config: ACDipoleConfig,
        closed_orbit_at_zero: pd.DataFrame,
        orbit_mode: str,
        optics: OpticsInput = OpticsInput(),
        model_errors: ModelOpticsErrors | None = None,
    ) -> ACDipolePzGenerator:
        """Freeze the data side of the pipeline and return a generator."""
        validate_input(data)
        resolved_acd = resolve_ac_dipole_config(model_details, config)
        acd = resolved_acd.config
        measured = (
            load_measurement(
                optics.measurement_dir,
                reverse_meas_tws=optics.reverse_measurement_order,
                bpm_names=_names(data),
                beta_from=optics.beta_from,
            )
            if optics.measurement_dir is not None
            else None
        )

        def prepare(frame: pd.DataFrame) -> PreparedACDInputs:
            return prepare_ac_dipole_inputs(
                _acd_data(frame),
                resolved_acd.optics_tws,
                ac_dipole_marker=acd.ac_dipole_marker,
                model=resolved_acd.model,
                dpx_tune=acd.driven_tunes[0],
                dpy_tune=acd.driven_tunes[1],
                bpm_upstream=acd.bpm_upstream,
                bpm_downstream=acd.bpm_downstream,
                reject_inconsistent_state=acd.reject_inconsistent_state,
                n_bpm=acd.n_bpm,
            )

        prepared = prepare(data)
        return cls(
            prepared=prepared,
            resolved_acd=resolved_acd,
            closed_orbit_at_zero=closed_orbit_at_zero,
            orbit_mode=orbit_mode,
            measured=measured,
            optics=optics,
            model_errors=model_errors,
            data=data.copy(deep=True),
            prepare=prepare,
        )

    @property
    def model(self) -> ACDipoleMadDriver:
        """The MAD-NG driver used for state transport (mutate magnets here)."""
        return self._resolved_acd.model

    def _apply_gains(
        self,
        bpm_gains: Mapping[tuple[str, str], float] | None,
        bpm_rolls: Mapping[str, float] | None,
    ) -> None:
        signature = (
            (
                tuple(sorted(bpm_gains.items())) if bpm_gains else None,
                tuple(sorted(bpm_rolls.items())) if bpm_rolls else None,
            )
            if bpm_gains or bpm_rolls
            else None
        )
        if signature == self._gains_signature:
            return
        if self._data is None or self._prepare is None:
            raise ValueError("BPM gains need a generator made by ACDipolePzGenerator.build")
        corrected = remove_bpm_readout(self._data, bpm_gains or {}, bpm_rolls)
        self._closed_orbit_at_zero = remove_bpm_readout(
            self._closed_orbit_read, bpm_gains or {}, bpm_rolls
        )
        self._prepared = self._prepare(corrected)
        self._gains_signature = signature

    def update(
        self,
        *,
        magnet_strengths: Mapping[str, float] | None = None,
        pt: float | None = None,
        knobs: Mapping[str, float] | None = None,
        bpm_gains: Mapping[tuple[str, str], float] | None = None,
        bpm_rolls: Mapping[str, float] | None = None,
    ) -> tfs.TfsDataFrame:
        """Recompute the ACD reconstruction from the generated model inputs.

        Args:
            bpm_gains: BPM gains ``{(plane, BPM): g}`` with ``plane`` ``"x"`` or ``"y"``,
                where a BPM reads ``(1 + g)`` times the position. The positions are
                divided by ``1 + g`` (variances by ``(1 + g)**2``), as is the
                ``closed_orbit_at_zero`` (read by the same BPMs), and the cleaning
                is redone from them, so it costs a re-preparation rather than a refit
                of the model. ``None`` or empty keeps the data as built.
            bpm_rolls: BPM rolls ``{BPM: theta}`` in rad, a BPM reading
                ``(1 + g) R(theta) (x, y)`` with ``R = [[cos, sin], [-sin, cos]]``; they are
                removed after the gains, from the data and the closed orbit alike.
            knobs: Knob variables (e.g. tune-correction knobs) to set on both
                models before reconstructing. A caller that holds the natural
                tunes to a measurement passes the knobs it rematched with
                *magnet_strengths* applied; the AC dipole stays installed at the
                driven tunes it was built with.
            magnet_strengths: New magnet strengths to apply to the persisted
                driver before reconstructing. When given, the driven optics and
                the undriven ``dp/p=0`` closed-orbit reference are regenerated
                from the mutated model (see
                :meth:`ACDipoleMadDriver.apply_strengths`). Tunes are *not*
                re-matched, so the strength change is observed directly.
            pt: New MAD-NG ``pt`` value. When given, the driver's energy
                coordinate is updated before reconstructing, so the
                marker-state transport and BPM momenta re-track at this energy.
                The reconstruction reads ``self.model.pt`` live, so no rebuild is
                needed. When ``None`` the driver's current ``pt`` is kept.

        Returns:
            The small 4-point ACD ``TfsDataFrame`` (summary in
            ``attrs["summary"]``). Also stored in :attr:`latest`.
        """
        pt_changed = pt is not None
        if pt_changed:
            updated_pt = float(pt)
            self.model.pt = updated_pt
            self._resolved_acd.optics_model.pt = updated_pt
        if knobs is not None:
            self.model.set_knobs(knobs)
            self._resolved_acd.optics_model.set_knobs(knobs)
        if magnet_strengths is not None:
            # Transport (undriven) and optics (driven) are separate models; both
            # must see the new strengths.
            self.model.apply_strengths(magnet_strengths)
            optics_model = self._resolved_acd.optics_model
            optics_model.apply_strengths(magnet_strengths)
        if magnet_strengths is not None or pt_changed or knobs is not None:
            optics_model = self._resolved_acd.optics_model
            self._closed_orbit_tws = self.model.run_twiss(
                observe=1, coupling=True, chrom=True, deltap=0.0
            )
            self._optics_tws = optics_model.run_twiss(
                observe=1,
                coupling=True,
                chrom=True,
                pt=self.model.pt,
            )
        self._apply_gains(bpm_gains, bpm_rolls)
        resolved_optics = _resolve(
            self._optics_tws,
            self._closed_orbit_tws,
            self._prepared.data,
            self._optics,
            self._model_errors,
            self._measured,
            dpp=_dpp(self.model.accelerator, self.model.pt),
        )
        reference = build_orbit_reference(
            self._closed_orbit_at_zero,
            self._orbit_mode,
            self._closed_orbit_tws,
            _reference_names(self._prepared.data, self._closed_orbit_tws),
        )
        self.latest = reconstruct_from_prepared(
            self._prepared,
            self._optics_tws,
            reference=reference,
            resolved_optics=resolved_optics,
        )
        return self.latest


class PzGenerator:
    """Repeated all-BPM reconstruction for fixed data and frame."""

    def __init__(
        self,
        *,
        data: pd.DataFrame,
        resolved_model: ResolvedModel,
        closed_orbit_at_zero: pd.DataFrame,
        orbit_mode: str,
        measured: LoadedMeasurement | None,
        optics: OpticsInput,
        model_errors: ModelOpticsErrors | None,
        info: bool,
        barrier_s: float | None,
    ) -> None:
        self._data = data.copy(deep=True)
        self._resolved_model = resolved_model
        self._optics_tws = self._resolved_model.tws
        self._closed_orbit_at_zero = closed_orbit_at_zero.copy(deep=True)
        self._orbit_mode = orbit_mode
        self._zero_tws = resolved_model.zero_tws
        self._measured = measured
        self._optics = optics
        self._model_errors = model_errors
        self._info = info
        self._barrier_s = barrier_s
        self.latest: pd.DataFrame | None = None

    @classmethod
    def build(
        cls,
        *,
        data: pd.DataFrame,
        model_details: ModelDetails,
        closed_orbit_at_zero: pd.DataFrame,
        orbit_mode: str,
        optics: OpticsInput = OpticsInput(),
        model_errors: ModelOpticsErrors | None = None,
        info: bool = True,
        barrier_s: float | None,
    ) -> PzGenerator:
        validate_input(data)
        resolved_model = resolve_model_details(model_details)
        measured = (
            load_measurement(
                optics.measurement_dir,
                reverse_meas_tws=optics.reverse_measurement_order,
                bpm_names=_names(data),
                beta_from=optics.beta_from,
            )
            if optics.measurement_dir is not None
            else None
        )
        return cls(
            data=data,
            resolved_model=resolved_model,
            closed_orbit_at_zero=closed_orbit_at_zero,
            orbit_mode=orbit_mode,
            measured=measured,
            optics=optics,
            model_errors=model_errors,
            info=info,
            barrier_s=barrier_s,
        )

    @property
    def model(self) -> ACDipoleMadDriver:
        """The MAD-NG driver used to generate the optics (mutate magnets here)."""
        return self._resolved_model.model

    def update(
        self,
        *,
        magnet_strengths: Mapping[str, float] | None = None,
        pt: float | None = None,
        bpm_names: Collection[str] | None = None,
    ) -> pd.DataFrame:
        """Recompute momentum for an optional BPM subset.

        When *magnet_strengths* is given they are applied to the persisted driver
        and the model optics are regenerated (a new closed orbit and new optics),
        without re-matching the tunes. The momentum remains the explicit value
        in the original :class:`ModelDetails`.
        """
        model = self._resolved_model.model
        if pt is not None:
            model.pt = float(pt)
        if magnet_strengths is not None:
            model.apply_strengths(magnet_strengths)
        if magnet_strengths is not None:
            self._zero_tws = model.run_twiss(observe=1, coupling=True, chrom=True, deltap=0.0)
        if magnet_strengths is not None or pt is not None:
            self._optics_tws = model.run_twiss(observe=1, coupling=True, chrom=True, pt=model.pt)
        resolved_optics = _resolve(
            self._optics_tws,
            self._zero_tws,
            self._data,
            self._optics,
            self._model_errors,
            self._measured,
            dpp=_dpp(model.accelerator, model.pt),
        )
        reference = build_orbit_reference(
            self._closed_orbit_at_zero,
            self._orbit_mode,
            self._zero_tws,
            _reference_names(self._data, self._zero_tws),
        )
        self.latest = reconstruct_momenta(
            self._data,
            resolved_optics,
            reference,
            pt=model.pt,
            info=self._info,
            barrier_s=self._barrier_s,
            bpm_names=bpm_names,
        )
        return self.latest
