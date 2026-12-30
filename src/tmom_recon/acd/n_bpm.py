"""N-BPM estimate of the BPM state on each side of the AC dipole.

The state ``(x, px, y, py)`` at the BPM next to the AC dipole is fitted turn by
turn, by weighted least squares, to that BPM's ``x``/``y`` and, per plane, the
readings of the ``n_bpms - 1`` BPMs on that side (never across the dipole) whose
phase advance from it is closest to a quarter turn, those within
``DEGENERACY_BAND`` of a multiple of half a turn excluded. ``n_bpms = 2`` is the
BPM and its pi/2 neighbour. The maps from that BPM to the others come from

- ``"optics"``: the optics at the BPMs (phase, mode beta and alpha) with
  ``f1001``/``f1010``, as coupled normalising matrices
  ``W = [[g I, C], [-C^+, g I]] diag(G_a^-1, G_b^-1)`` (Calaga et al., PRSTAB 8,
  034001 (2005); ``R = adj(C) / g`` from
  ``optics_functions.coupling.rmatrix_from_coupling``). The model's coupling
  comes from its MAD-NG coupled twiss (:func:`model_coupling`); measured
  ``f1001``/``f1010`` replace it where omc3 wrote them. MAD-NG's ``betx`` is the
  mode beta; a measured beta is taken as the mode beta (they differ by
  ``g^2 = 1 + O(|f|^2)``).
- ``"model"``: the MAD-NG transport model (linear maps about the restored orbit,
  then about the mean fitted state).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

import numpy as np
import pandas as pd

from tmom_recon.momentum_dispersion import normalising_matrices
from tmom_recon.optics import COUPLING_FILES
from tmom_recon.physics.bpm_phases import ranked_phase_candidates

if TYPE_CHECKING:
    from tmom_recon.orbit_reference import OrbitReference

    from .madng_driver import ACDipoleMadDriver
    from .models import ACDipoleBPMSelection

NBpmMaps = Literal["optics", "model"]
MIN_N_BPMS = 2
COUPLING_COLUMNS = tuple(column for pair in COUPLING_FILES.values() for column in pair)
STATE = ("x", "px", "y", "py")
# Rows of (x, px, y, py) that a BPM reads.
POSITION_ROWS = (0, 2)
# Model maps: linearise about the restored orbit, then about the mean fitted state.
MODEL_LINEARISATION_PASSES = 2

PLANES = {"x": ("mu1", "q1"), "y": ("mu2", "q2")}

# (BPM name, plane, measurement turn minus kick turn)
MeasurementKey = tuple[str, str, int]


@dataclass(frozen=True)
class NBpmEstimate:
    """How many BPMs per side and plane, and where their maps come from."""

    n_bpms: int = 2
    maps: NBpmMaps = "optics"

    def __post_init__(self) -> None:
        if self.n_bpms < MIN_N_BPMS:
            raise ValueError(f"n_bpms={self.n_bpms}: a 4D state needs at least {MIN_N_BPMS} BPMs")
        if self.maps not in ("optics", "model"):
            raise ValueError(f"maps must be 'optics' or 'model', got {self.maps!r}")


#: The BPM and its pi/2 neighbour, optics maps.
DEFAULT_N_BPM = NBpmEstimate()


@dataclass(frozen=True)
class NBpmSideState:
    """Fitted absolute state at the side's BPM, per turn.

    Attributes:
        frame: ``turn, name, x, px, y, py, var_x, var_px, var_y, var_py``.
        state_jacobian: ``d(x, px, y, py) / d reading`` per key, shape ``(4, n_turns)``.
        variances: Mean reading variance per ``(bpm, plane)`` [m^2].
    """

    frame: pd.DataFrame
    state_jacobian: dict[MeasurementKey, np.ndarray]
    variances: dict[tuple[str, str], float]


def _turn_offset(start: int, index: int, step: int) -> int:
    """Turn of a reading at *index* relative to *start*'s, walking by *step*."""
    return step if (index - start) * step < 0 else 0


def side_readings(
    tws_bpm: pd.DataFrame,
    bpm_order: list[str],
    own: str,
    other: str,
    *,
    step: int,
    n_bpms: int,
) -> list[MeasurementKey]:
    """*own*'s ``x``/``y``, then per plane the ``n_bpms - 1`` best-phased BPMs by *step*.

    Candidates run from *own* by *step* up to, not including, *other* (across the
    AC dipole), ranked by :func:`~tmom_recon.physics.bpm_phases.ranked_phase_candidates`
    on the phase advance from *own* (``mu1``/``mu2`` and tunes ``q1``/``q2``).
    """
    start = bpm_order.index(own)
    count = (bpm_order.index(other) - start) * step % len(bpm_order) - 1
    indices = [(start + step * k) % len(bpm_order) for k in range(1, count + 1)]
    names = [bpm_order[i] for i in indices]
    offsets = np.array([_turn_offset(start, i, step) for i in indices])
    readings: list[MeasurementKey] = [(own, "x", 0), (own, "y", 0)]
    for plane, (mu, tune) in PLANES.items():
        q = float(tws_bpm.headers[tune])
        mu_k = tws_bpm.loc[names, mu].to_numpy(float)
        advance = step * (mu_k + offsets * q - float(tws_bpm.at[own, mu]))
        ranked = ranked_phase_candidates(advance)
        if len(ranked) < n_bpms - 1:
            raise ValueError(
                f"n_bpms={n_bpms}: {own} has {len(ranked)} non-degenerate {plane} BPMs "
                f"before the AC dipole, at most n_bpms={len(ranked) + 1}"
            )
        readings += [(names[i], plane, int(offsets[i])) for i in ranked[: n_bpms - 1]]
    return readings


def _bpms(readings: list[MeasurementKey]) -> tuple[list[str], np.ndarray]:
    """Distinct BPMs of *readings* in order of appearance, with their turn offsets."""
    offsets = dict.fromkeys(name for name, _, _ in readings)
    for name, _, offset in readings:
        offsets[name] = offset
    return list(offsets), np.array(list(offsets.values()), dtype=int)


def _readings(
    data: pd.DataFrame, readings: list[MeasurementKey]
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Turns, the *readings* per turn ``(n_turns, n_readings)`` and their variances.

    Only turns with every reading present are kept.
    """
    wide = data.pivot_table(
        index="turn", columns="name", values=["x", "y", "var_x", "var_y"], observed=True
    )
    turns = wide.index.to_numpy(dtype=int)
    values, variances = [], []
    for name, plane, offset in readings:
        values.append(wide[(plane, name)].reindex(turns + offset).to_numpy(float))
        variances.append(wide[(f"var_{plane}", name)].reindex(turns + offset).to_numpy(float))
    readings, variance = np.column_stack(values), np.column_stack(variances)
    valid = np.isfinite(readings).all(axis=1) & np.isfinite(variance).all(axis=1)
    return turns[valid], readings[valid], variance[valid]


def _weighted_fit(
    design: np.ndarray, readings: np.ndarray, variance: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-turn weighted least squares: states ``(n, 4)``, covariances, gains ``(n, 4, m)``."""
    weights = 1.0 / variance
    normal = np.einsum("ti,ia,ib->tab", weights, design, design)
    covariance = np.linalg.inv(normal)
    gain = np.einsum("tab,ib,ti->tai", covariance, design, weights)
    return np.einsum("tai,ti->ta", gain, readings), covariance, gain


def _jacobian_and_variances(
    readings: list[MeasurementKey], gain: np.ndarray, variance: np.ndarray
) -> tuple[dict[MeasurementKey, np.ndarray], dict[tuple[str, str], float]]:
    jacobian = {key: gain[:, :, j].T for j, key in enumerate(readings)}
    variances = {
        (name, plane): float(variance[:, j].mean()) for j, (name, plane, _) in enumerate(readings)
    }
    return jacobian, variances


def _side_frame(
    name: str, turns: np.ndarray, state: np.ndarray, covariance: np.ndarray
) -> pd.DataFrame:
    frame = pd.DataFrame({"turn": turns, "name": name})
    for i, coord in enumerate(STATE):
        frame[coord] = state[:, i]
        frame[f"var_{coord}"] = covariance[:, i, i]
    return frame


def _rotation(phase: float) -> np.ndarray:
    cos, sin = np.cos(phase), np.sin(phase)
    return np.array([[cos, sin], [-sin, cos]])


def _adjugate(m: np.ndarray) -> np.ndarray:
    return np.array([[m[1, 1], -m[0, 1]], [-m[1, 0], m[0, 0]]])


def _inverse_courant_snyder(beta: float, alpha: float) -> np.ndarray:
    root = np.sqrt(beta)
    return np.array([[root, 0.0], [-alpha / root, 1 / root]])


def model_coupling(tws: pd.DataFrame) -> pd.DataFrame:
    """``f1001``/``f1010`` (``COUPLING_COLUMNS``) of a MAD-NG coupled twiss, per row.

    ``C`` and ``g`` come from MAD-NG's normalising matrix ``A`` (``A_xx = g G_a^-1 R_a``,
    ``A_xy = C G_b^-1 R_b``, ``A_yy = g G_b^-1 R_b``); the RDTs from
    :func:`optics_functions.coupling.coupling_via_cmatrix` with ``R = adj(C) / g``.
    """
    from optics_functions.coupling import coupling_via_cmatrix

    a = normalising_matrices(tws, (0.0, 0.0))
    axx, axy, ayy = a[:, :2, :2], a[:, :2, 2:], a[:, 2:, 2:]
    gamma = np.sqrt(np.linalg.det(axx))
    c = gamma[:, None, None] * axy @ np.linalg.inv(ayy)
    r = np.stack([c[:, 1, 1], -c[:, 0, 1], -c[:, 1, 0], c[:, 0, 0]], axis=1) / gamma[:, None]
    mode = {}
    for label, block in (("X", axx), ("Y", ayy)):
        m = block / gamma[:, None, None]
        sigma = m @ m.transpose(0, 2, 1)
        mode[f"BET{label}"], mode[f"ALF{label}"] = sigma[:, 0, 0], -sigma[:, 0, 1]
    rdts = coupling_via_cmatrix(
        pd.DataFrame({**mode, **dict(zip(("R11", "R12", "R21", "R22"), r.T, strict=True))})
    )
    out = pd.DataFrame(index=tws.index)
    for rdt, (real, imag) in COUPLING_FILES.items():
        values = rdts[rdt.upper()].to_numpy(complex)
        out[real], out[imag] = values.real, values.imag
    return out


def coupled_normalising_matrix(row: pd.Series) -> np.ndarray:
    """``W`` with ``(x, px, y, py) = W (a, pa, b, pb)`` in normalised mode coordinates.

    ``R`` comes from :func:`optics_functions.coupling.rmatrix_from_coupling`, which
    returns ``R = adj(C) / g``; hence ``g = 1 / sqrt(1 + det R)`` and ``C = g adj(R)``.
    """
    from optics_functions.coupling import rmatrix_from_coupling

    frame = pd.DataFrame(
        {
            "BETX": [row["betx"]],
            "BETY": [row["bety"]],
            "ALFX": [row["alfx"]],
            "ALFY": [row["alfy"]],
            "F1001": [complex(row["f1001r"], row["f1001i"])],
            "F1010": [complex(row["f1010r"], row["f1010i"])],
        }
    )
    r = rmatrix_from_coupling(frame)[["R11", "R12", "R21", "R22"]].to_numpy(float).reshape(2, 2)
    gamma = 1.0 / np.sqrt(1.0 + np.linalg.det(r))
    c = gamma * _adjugate(r)
    v = np.block([[gamma * np.eye(2), c], [-_adjugate(c), gamma * np.eye(2)]])
    zero = np.zeros((2, 2))
    inverse_g = np.block(
        [
            [_inverse_courant_snyder(row["betx"], row["alfx"]), zero],
            [zero, _inverse_courant_snyder(row["bety"], row["alfy"])],
        ]
    )
    return v @ inverse_g


def optics_maps(
    tws_bpm: pd.DataFrame, own: str, names: list[str], offsets: np.ndarray
) -> np.ndarray:
    """Linear maps from *own*'s state to the ``(x, y)`` of *names*, ``(n, 2, 4)``."""
    headers = tws_bpm.headers
    tunes = (float(headers["q1"]), float(headers["q2"]))
    rows = tws_bpm.loc[[own, *names]]
    if rows[list(COUPLING_COLUMNS)].isna().any().any():
        raise ValueError(f"Coupling is missing at some of {[own, *names]}")
    inverse_own = np.linalg.inv(coupled_normalising_matrix(rows.loc[own]))
    maps = np.empty((len(names), 2, 4))
    zero = np.zeros((2, 2))
    for k, (name, offset) in enumerate(zip(names, offsets, strict=True)):
        advance = [
            2 * np.pi * (rows.at[name, mu] + offset * q - rows.at[own, mu])
            for mu, q in zip(("mu1", "mu2"), tunes, strict=True)
        ]
        rotation = np.block([[_rotation(advance[0]), zero], [zero, _rotation(advance[1])]])
        full = coupled_normalising_matrix(rows.loc[name]) @ rotation @ inverse_own
        maps[k] = full[list(POSITION_ROWS)]
    return maps


def _dispersive_offset(tws_bpm: pd.DataFrame, name: str, pt: float) -> np.ndarray:
    """``(x, px, y, py)`` of the dispersive orbit at *pt* about the ``pt = 0`` orbit."""
    row = tws_bpm.loc[name]
    first = [row.get(f"d{c}", 0.0) for c in ("x", "px", "y", "py")]
    second = [row.get(f"dd{c}", 0.0) for c in ("x", "px", "y", "py")]
    return pt * np.nan_to_num(np.array(first, float)) + pt**2 * np.nan_to_num(
        np.array(second, float)
    )


def fit_side_state(
    estimate: NBpmEstimate,
    *,
    data: pd.DataFrame,
    tws_bpm: pd.DataFrame,
    bpm_order: list[str],
    selection: ACDipoleBPMSelection,
    side: str,
    reference: OrbitReference,
    model: ACDipoleMadDriver,
) -> NBpmSideState:
    """Fit the absolute state at *side*'s BPM from its N BPMs.

    Args:
        estimate: N and the map source.
        data: Readings with the setting-zero orbit already subtracted.
        tws_bpm: BPM optics (resolved), with tune headers ``q1``/``q2``.
        bpm_order: Available BPMs in lattice order.
        selection: The BPMs next to the AC dipole.
        side: ``"upstream"`` or ``"downstream"``.
        reference: The subtracted orbit and the state restored after it.
        model: MAD-NG transport model (maps for ``"model"``).
    """
    step = -1 if side == "upstream" else 1
    own, other = (
        (selection.upstream, selection.downstream)
        if side == "upstream"
        else (selection.downstream, selection.upstream)
    )
    readings = side_readings(tws_bpm, bpm_order, own, other, step=step, n_bpms=estimate.n_bpms)
    names, offsets = _bpms(readings)
    others, other_offsets = names[1:], offsets[1:]
    turns, values, variance = _readings(data, readings)
    restored = reference.restored
    origin = restored.loc[own, list(STATE)].to_numpy(float)
    rows = [
        (names.index(name), POSITION_ROWS.index(STATE.index(plane))) for name, plane, _ in readings
    ]

    def design(maps: np.ndarray) -> np.ndarray:
        full = np.concatenate([np.eye(4)[None, list(POSITION_ROWS)], maps])
        return np.array([full[k, p] for k, p in rows])

    if estimate.maps == "model":
        absolute = values + np.array([restored.at[name, plane] for name, plane, _ in readings])
        point = origin
        for _ in range(MODEL_LINEARISATION_PASSES):
            positions, maps, model_offsets = model.position_maps(own, others, point, direction=step)
            if not np.array_equal(model_offsets, other_offsets):
                raise ValueError(f"Model turn offsets {model_offsets} differ from {other_offsets}")
            full = np.concatenate([point[None, list(POSITION_ROWS)], positions])
            predicted = np.array([full[k, p] for k, p in rows])
            state, covariance, gain = _weighted_fit(design(maps), absolute - predicted, variance)
            state = state + point
            point = state.mean(axis=0)
    else:
        dispersive = np.array([_dispersive_offset(tws_bpm, name, model.pt) for name in names])
        betatron = values - np.array([dispersive[k, POSITION_ROWS[p]] for k, p in rows])
        maps = optics_maps(tws_bpm, own, others, other_offsets)
        state, covariance, gain = _weighted_fit(design(maps), betatron, variance)
        state = state + dispersive[0] + origin

    jacobian, variances = _jacobian_and_variances(readings, gain, variance)
    return NBpmSideState(_side_frame(own, turns, state, covariance), jacobian, variances)
