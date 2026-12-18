"""AC-dipole fit pipeline and public entry point."""

from __future__ import annotations

import contextlib
import dataclasses
import logging
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import tfs

from tmom_recon.data.checks import validate_input
from tmom_recon.lattice.names import normalise_measurement_names
from tmom_recon.optics import (
    ALPHA_COLUMNS,
    BETA_COLUMNS,
    DISPERSION_COLUMNS,
    PHASE_COLUMNS,
    SECOND_ORDER_DISPERSION_COLUMNS,
    ResolvedOptics,
)

from .cleaning import _clean_ac_dipole_states, _state_estimate
from .kick_uncertainty import PLANES, kick_jacobian, kick_std
from .models import (
    ACDipoleBPMSelection,
    ACDipoleFitResult,
    ACDipoleHarmonicFit,
    ACDipoleSide,
    ACDipoleStateEstimate,
    ACDipoleStateSeries,
)
from .n_bpm import (
    COUPLING_COLUMNS,
    DEFAULT_N_BPM,
    NBpmEstimate,
    fit_side_state,
    model_coupling,
)
from .selection import resolve_name, select_ac_dipole_bpms
from .transport import (
    build_tracked_state_table,
    transport_marker_state_to_bpm,
)

if TYPE_CHECKING:
    from tmom_recon.orbit_reference import OrbitReference

    from .madng_driver import ACDipoleMadDriver

LOGGER = logging.getLogger(__name__)

SUMMARY_ATTR_NAME = "summary"

# Optics columns taken from a resolved twiss (see tmom_recon.optics.resolve_optics)
# when one is supplied; error/variance columns are copied alongside.
ACD_TWISS_OVERRIDE_COLUMNS = frozenset(
    PHASE_COLUMNS
    + BETA_COLUMNS
    + ALPHA_COLUMNS
    + DISPERSION_COLUMNS
    + SECOND_ORDER_DISPERSION_COLUMNS
    + COUPLING_COLUMNS
)


def _normalise_supplied_tune(label: str, tune: float) -> float:
    """Fold a driven tune into ``(0, 0.5)``; *label* names it in errors."""
    tune_value = float(tune)
    if not np.isfinite(tune_value):
        raise ValueError(f"Provided {label} AC-dipole tune must be finite")
    fractional = tune_value % 1.0
    if np.isclose(fractional, 0.0):
        raise ValueError(f"Provided {label} AC-dipole tune must have a non-zero fractional part")
    if fractional > 0.5:
        fractional = 1.0 - fractional
    if not (0.0 < fractional < 0.5):
        raise ValueError(f"Provided {label} AC-dipole tune must map to 0 < tune < 0.5")
    return float(fractional)


# ---------------------------------------------------------------------------
# Logging helpers
# ---------------------------------------------------------------------------


def _log_harmonic_fit_quality(
    *,
    label: str,
    observed: np.ndarray,
    fitted: np.ndarray,
    variances: np.ndarray | None = None,
) -> float:
    """Log RMSE, MAE, NRMSE, and weighted R² for a harmonic fit.

    Args:
        label: Coordinate label used in log messages (e.g. ``"dpx"``).
        observed: Raw observed kick values per turn.
        fitted: Fitted kick values per turn.
        variances: Optional per-turn variances. When supplied, the primary R²
            uses the same inverse-variance weights as the harmonic fit.
    """
    observed_arr = np.asarray(observed, dtype=float)
    fitted_arr = np.asarray(fitted, dtype=float)
    obs = observed_arr
    fit = fitted_arr
    residual = obs - fit
    rmse = float(np.sqrt(np.mean(residual**2)))
    mae = float(np.mean(np.abs(residual)))

    obs_centered = obs - np.mean(obs)
    sst = float(np.dot(obs_centered, obs_centered))
    unweighted_r_squared = (
        float("nan") if sst <= 0.0 else 1.0 - float(np.dot(residual, residual)) / sst
    )

    r_squared = unweighted_r_squared
    if variances is not None:
        weights = 1.0 / np.asarray(variances, dtype=float)
        mean_w = float(np.average(obs, weights=weights))
        weighted_sst = float(np.sum(weights * (obs - mean_w) ** 2))
        weighted_sse = float(np.sum(weights * (obs - fit) ** 2))
        r_squared = float("nan") if weighted_sst <= 0.0 else 1.0 - weighted_sse / weighted_sst

    peak_to_peak = float(np.ptp(obs))
    nrmse = float("nan") if peak_to_peak <= 0.0 else rmse / peak_to_peak

    LOGGER.info(
        "AC-dipole %s fit quality over %d turns: RMSE=%.3e rad, MAE=%.3e rad, "
        "NRMSE=%.3e, weighted R^2=%.6f, unweighted R^2=%.6f",
        label,
        len(obs),
        rmse,
        mae,
        nrmse,
        r_squared,
        unweighted_r_squared,
    )
    return r_squared


def _log_harmonic_fit_parameters(
    *, label: str, reference_tune: float, fit: ACDipoleHarmonicFit
) -> None:
    """Log the parameters of a fitted harmonic.

    Args:
        label: Coordinate label (e.g. ``"dpx"``).
        reference_tune: The driven tune used as the fit seed.
        fit: The fitted :class:`ACDipoleHarmonicFit`.
    """
    LOGGER.info(
        "AC-dipole %s harmonic fit: reference tune=%.6f, fitted tune=%.6f, "
        "amplitude=%.3e rad, phase=%.6f rad",
        label,
        reference_tune,
        fit.tune,
        fit.amplitude,
        fit.phase,
    )


# ---------------------------------------------------------------------------
# Summary DataFrame assembly
# ---------------------------------------------------------------------------


def _merge_bpm_results(
    upstream_frame: pd.DataFrame,
    downstream_frame: pd.DataFrame,
) -> pd.DataFrame:
    """Merge the upstream/downstream per-turn momentum estimates on ``turn``.

    Identity metadata (marker name, BPM names) is *not* copied per row
    here; it lives once in the output headers/``attrs`` (see
    :func:`_build_output_metadata`).

    Args:
        upstream_frame: Reconstructed-momentum DataFrame for the upstream BPM.
        downstream_frame: Reconstructed-momentum DataFrame for the downstream BPM.

    Returns:
        DataFrame joined on ``turn`` with the per-plane BPM momentum columns.
    """
    upstream_out = upstream_frame[["turn", "px", "py"]].rename(
        columns={"px": "px_bpm_upstream", "py": "py_bpm_upstream"}
    )
    downstream_out = downstream_frame[["turn", "px", "py"]].rename(
        columns={"px": "px_bpm_downstream", "py": "py_bpm_downstream"}
    )
    return upstream_out.merge(downstream_out, on="turn", how="inner")


def _build_state_rows(
    *,
    row_type: str,
    name: str,
    turns: np.ndarray,
    x: np.ndarray | pd.Series,
    px: np.ndarray | pd.Series,
    y: np.ndarray | pd.Series,
    py: np.ndarray | pd.Series,
    var_x: np.ndarray | pd.Series | float | None = None,
    var_px: np.ndarray | pd.Series | float | None = None,
    var_y: np.ndarray | pd.Series | float | None = None,
    var_py: np.ndarray | pd.Series | float | None = None,
) -> pd.DataFrame:
    n_turns = len(turns)

    def _variance_array(value):
        if value is None:
            return np.full(n_turns, np.nan, dtype=float)
        if np.isscalar(value):
            return np.full(n_turns, float(value), dtype=float)  # ty:ignore[invalid-argument-type]
        return np.asarray(value, dtype=float)

    return pd.DataFrame(
        {
            "row_type": row_type,
            "name": name,
            "turn": turns.astype(int, copy=False),
            "x": np.asarray(x, dtype=float),
            "px": np.asarray(px, dtype=float),
            "y": np.asarray(y, dtype=float),
            "py": np.asarray(py, dtype=float),
            "var_x": _variance_array(var_x),
            "var_px": _variance_array(var_px),
            "var_y": _variance_array(var_y),
            "var_py": _variance_array(var_py),
        }
    )


def _build_marker_state_rows(
    *,
    turns: np.ndarray,
    model: ACDipoleMadDriver,
    marker_states: list[tuple[ACDipoleSide, ACDipoleStateEstimate]],
) -> pd.DataFrame:
    """Build marker-side output rows for the supplied state estimates.

    Args:
        turns: Turn numbers array.
        model: MAD-NG driver, used to resolve the marker element name per side.
        marker_states: ``(side, marker_state)`` pairs; each side supplies the row
            type and marker end. The estimate may be raw or cleaned.

    Returns:
        Concatenated marker state rows, one group per side.
    """
    return pd.concat(
        [
            _build_state_rows(
                row_type=side.marker_row_type,
                name=model.accelerator.acd_marker_name(side.marker_end),
                turns=turns,
                x=estimate.state.x,
                px=estimate.state.px,
                y=estimate.state.y,
                py=estimate.state.py,
                var_x=estimate.var_x,
                var_px=estimate.var_px,
                var_y=estimate.var_y,
                var_py=estimate.var_py,
            )
            for side, estimate in marker_states
        ],
        ignore_index=True,
    )


def _build_bpm_state_rows(
    side: ACDipoleSide,
    *,
    turns: np.ndarray,
    cleaned_bpm_state: ACDipoleStateSeries,
) -> pd.DataFrame:
    """Build the output rows for *side*'s BPM.

    Positions come from the measured/reconstructed frame; momenta are the
    cleaned marker state transported back to the BPM.

    Args:
        side: The side whose BPM is emitted.
        turns: Turn numbers array.
        cleaned_bpm_state: Cleaned state transported from the marker to the BPM.

    Returns:
        A state-row DataFrame for the BPM.
    """
    frame = side.frame
    return _build_state_rows(
        row_type=side.bpm_row_type,
        name=side.bpm,
        turns=turns,
        x=frame["x"],
        px=cleaned_bpm_state.px,
        y=frame["y"],
        py=cleaned_bpm_state.py,
        var_x=frame.get("var_x"),
        var_px=frame.get("var_px"),
        var_y=frame.get("var_y"),
        var_py=frame.get("var_py"),
    )


def _build_output_metadata(
    *,
    marker_name: str,
    selection: ACDipoleBPMSelection,
    dpx_fit: ACDipoleHarmonicFit,
    dpy_fit: ACDipoleHarmonicFit,
    pt_used: float,
) -> dict[str, object]:
    """Build the single-source metadata dict used for both TFS headers and attrs.

    Args:
        marker_name: Name of the AC-dipole marker element.
        selection: The selected upstream/downstream BPM pair.
        dpx_fit: Horizontal kick fit.
        dpy_fit: Vertical kick fit.
        pt_used: The MAD-NG pt value that was used.

    Returns:
        Dict suitable for use as both TFS headers and ``result.attrs``.
    """
    return {
        "acd_marker": marker_name,
        "bpm_upstream": selection.upstream,
        "bpm_downstream": selection.downstream,
        "dpx_tune": dpx_fit.tune,
        "dpx_amplitude": dpx_fit.amplitude,
        "dpx_phase": dpx_fit.phase,
        "dpy_tune": dpy_fit.tune,
        "dpy_amplitude": dpy_fit.amplitude,
        "dpy_phase": dpy_fit.phase,
        "pt_used": pt_used,
        "kick_model_type": "constant_envelope",
    }


def _assemble_result_dataframe(
    result: pd.DataFrame,
    *,
    fit: ACDipoleFitResult,
    pt_est: float,
) -> pd.DataFrame:
    """Populate all output columns on the per-turn summary DataFrame.

    Args:
        result: Base DataFrame from :func:`_merge_bpm_results`.
        fit: The full fit result from :func:`_fit_ac_dipole_from_frames`.
        pt_est: Estimated MAD-NG pt.

    Returns:
        *result* with all ACD output columns populated.
    """
    result["dpx_rad"] = fit.dpx_raw
    result["dpy_rad"] = fit.dpy_raw
    result["dpx_fit_rad"] = fit.dpx_fit.fitted
    result["dpy_fit_rad"] = fit.dpy_fit.fitted
    result["pt_used"] = pt_est
    return result


# ---------------------------------------------------------------------------
# Core fitting pipeline
# ---------------------------------------------------------------------------


def _tracked_marker_table(side: ACDipoleSide, model: ACDipoleMadDriver) -> pd.DataFrame:
    """Transport *side*'s BPM state to the marker."""
    return build_tracked_state_table(
        side.frame, model, source_name=side.bpm, direction=side.direction
    )


def _fit_ac_dipole_from_frames(
    *,
    summary: pd.DataFrame,
    turns: np.ndarray,
    upstream_side: ACDipoleSide,
    downstream_side: ACDipoleSide,
    model: ACDipoleMadDriver,
    dpx_tune: float,
    dpy_tune: float,
) -> ACDipoleFitResult:
    """Run the full AC-dipole fit and cleaning pipeline.

    Args:
        summary: Merged BPM momenta (:func:`_merge_bpm_results`).
        turns: Integer turn labels of ``summary``.
        upstream_side: Upstream side (BPM frame + transport conventions).
        downstream_side: Downstream side.
        model: MAD-NG driver used for state transport.
        dpx_tune: Fractional horizontal driven tune.
        dpy_tune: Fractional vertical driven tune.

    Returns:
        An :class:`ACDipoleFitResult` with all intermediate and final quantities.
    """
    upstream_table = _tracked_marker_table(upstream_side, model)
    downstream_table = _tracked_marker_table(downstream_side, model)

    raw_upstream = _state_estimate(turns, upstream_table)
    raw_downstream = _state_estimate(turns, downstream_table)
    cleaning = _clean_ac_dipole_states(
        turns,
        upstream_table,
        downstream_table,
        dpx_tune=dpx_tune,
        dpy_tune=dpy_tune,
    )
    # The raw jump relative to the closed-orbit step: that step is an orbit-angle
    # difference, not a kick, so the zero-mean fit is compared with what is left.
    dpx_raw = raw_downstream.state.px - raw_upstream.state.px - cleaning.dpx_orbit_step
    dpy_raw = raw_downstream.state.py - raw_upstream.state.py - cleaning.dpy_orbit_step

    r2s = {}
    for label, tune, fit, raw, variance in (
        (
            "dpx",
            dpx_tune,
            cleaning.dpx_fit,
            dpx_raw,
            raw_upstream.var_px + raw_downstream.var_px,
        ),
        (
            "dpy",
            dpy_tune,
            cleaning.dpy_fit,
            dpy_raw,
            raw_upstream.var_py + raw_downstream.var_py,
        ),
    ):
        _log_harmonic_fit_parameters(label=label, reference_tune=tune, fit=fit)
        r2s[label] = _log_harmonic_fit_quality(
            label=label,
            observed=raw,
            fitted=fit.fitted,
            variances=variance,
        )

    return ACDipoleFitResult(
        summary=summary,
        turns=turns,
        raw_upstream=raw_upstream,
        raw_downstream=raw_downstream,
        cleaned_upstream=cleaning.upstream,
        cleaned_downstream=cleaning.downstream,
        dpx_raw=dpx_raw,
        dpy_raw=dpy_raw,
        dpx_fit=cleaning.dpx_fit,
        dpy_fit=cleaning.dpy_fit,
        dpx_r2=r2s["dpx"],
        dpy_r2=r2s["dpy"],
    )


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class PreparedACDInputs:
    """Optics-independent inputs for AC-dipole reconstruction.

    Produced once by :func:`prepare_ac_dipole_inputs` and consumed (possibly
    many times, with different model twisses) by
    :func:`reconstruct_from_prepared`. Holding the frozen, noise-injected,
    name-normalised, BPM-filtered measurement data here means a re-run for a
    new optics never re-validates, re-injects noise, or re-selects BPMs.

    Note:
        ``data`` still carries the closed orbit; it is removed per
        reconstruction because the closed-orbit reference depends on the twiss.

    Attributes:
        data: Frozen measurement data, filtered to the available BPMs.
        model: MAD-NG driver used for state transport.
        marker_name: Resolved AC-dipole marker element name.
        selection: Selected upstream/downstream BPM pair.
        lattice_names: Lattice element names (used to normalise twiss indices).
        lattice_bpm_order: Available BPMs in lattice order.
        dpx_tune_frac, dpy_tune_frac: Driven tunes folded into ``(0, 0.5)``.
        n_bpm: How each side's BPM state is fitted (:mod:`.n_bpm`).
    """

    data: pd.DataFrame
    model: ACDipoleMadDriver
    marker_name: str
    selection: ACDipoleBPMSelection
    lattice_names: list[str]
    lattice_bpm_order: list[str]
    dpx_tune_frac: float
    dpy_tune_frac: float
    reject_inconsistent_state: bool
    n_bpm: NBpmEstimate


def prepare_ac_dipole_inputs(
    orig_data: pd.DataFrame,
    tws: pd.DataFrame,
    *,
    ac_dipole_marker: str,
    model: ACDipoleMadDriver,
    dpx_tune: float,
    dpy_tune: float,
    bpm_upstream: str | None = None,
    bpm_downstream: str | None = None,
    reject_inconsistent_state: bool = True,
    n_bpm: NBpmEstimate = DEFAULT_N_BPM,
) -> PreparedACDInputs:
    """Run the optics-independent half of the AC-dipole reconstruction once.

    Validates and copies *orig_data*, injects measurement noise a single time,
    normalises BPM/twiss names, selects the AC-dipole BPMs, filters the
    data to those BPMs, and folds the driven tunes into ``(0, 0.5)``. The
    result feeds :func:`reconstruct_from_prepared`, which may be called
    repeatedly with different model twisses.

    Args:
        orig_data: Turn-by-turn BPM measurement DataFrame (``name, turn, x, y``
            and optionally ``var_x, var_y``).
        tws: A model twiss used only to determine which measured BPMs are present
            in the optics (the BPM set is assumed stable across updates).
        ac_dipole_marker: Lattice element name at which the kick is modelled.
        model: MAD-NG driver providing the lattice element ordering.
        dpx_tune: Horizontal driven tune (folded into ``(0, 0.5)``).
        dpy_tune: Vertical driven tune.
        bpm_upstream: Optional explicit upstream BPM name.
        bpm_downstream: Optional explicit downstream BPM name.
        reject_inconsistent_state: Raise :class:`ACDipoleStateConsistencyError`
            when a reconstructed BPM state disagrees with the model. ``False``
            only logs; the verdict is then in ``attrs["acd_state_consistency"]``
            and the caller must check it.
        n_bpm: See :class:`PreparedACDInputs`.

    Returns:
        A :class:`PreparedACDInputs` bundle.
    """
    validate_input(orig_data)
    data = orig_data.copy(deep=True)
    with contextlib.suppress(AttributeError, TypeError, ValueError):
        data["name"] = data["name"].astype("category")

    lattice_names = [str(name) for name in model.twiss_elements.index]
    marker_name = resolve_name(ac_dipole_marker, lattice_names)
    data = normalise_measurement_names(data, lattice_names)

    tws = tws.copy(deep=True)
    tws.index = tws.index.astype(str).str.upper()
    measured_bpm_names = [str(name) for name in data["name"].unique()]
    available_bpm_names = [name for name in measured_bpm_names if name in set(tws.index)]
    selection = select_ac_dipole_bpms(
        model.twiss_elements,
        marker_name,
        available_bpm_names,
        bpm_upstream=bpm_upstream,
        bpm_downstream=bpm_downstream,
    )
    LOGGER.info(
        "Reconstructing AC-dipole kick at %s using upstream BPM %s and downstream BPM %s",
        marker_name,
        selection.upstream,
        selection.downstream,
    )

    data = data[data["name"].isin(available_bpm_names)].copy(deep=True)
    lattice_bpm_order = [
        str(name) for name in model.twiss_elements.index if str(name) in set(available_bpm_names)
    ]

    return PreparedACDInputs(
        data=data,
        model=model,
        marker_name=marker_name,
        selection=selection,
        lattice_names=lattice_names,
        lattice_bpm_order=lattice_bpm_order,
        dpx_tune_frac=_normalise_supplied_tune("dpx", float(dpx_tune)),
        dpy_tune_frac=_normalise_supplied_tune("dpy", float(dpy_tune)),
        reject_inconsistent_state=reject_inconsistent_state,
        n_bpm=n_bpm,
    )


class ACDipoleStateConsistencyError(ValueError):
    """The reconstructed BPM state disagrees with the model's prediction.

    Its own type, so a batch caller can act on *this* verdict -- excluding the
    acquisition it came from -- without catching unrelated ``ValueError`` or
    matching on the message. It is a rejection of one measurement, not a bug:
    the usual cause is an acquisition whose driven amplitude is too close to the
    BPM noise floor, and the correct response is to drop that file, never to
    widen the tolerance.

    Attributes:
        bpm_name: BPM the check failed at.
        coord: Coordinate that failed (``"x"`` or ``"px"``).
        max_residual: Largest per-turn residual [m or rad].
        state_amplitude: Amplitude of the predicted state [m or rad].
        tolerance: Tolerance that was applied.
        records: Verdict record per coordinate checked before the rejection,
            in the same shape as the ``acd_state_consistency`` attribute an
            accepted reconstruction carries.
    """

    def __init__(
        self,
        bpm_name: str,
        coord: str,
        max_residual: float,
        state_amplitude: float,
        tolerance: float,
    ) -> None:
        relative = f"{100 * max_residual / state_amplitude:.1f}%" if state_amplitude else "inf"
        branch = (
            "below the 1 mm relative-branch threshold"
            if state_amplitude < 1e-3
            else "on the 10% relative branch"
        )
        message = (
            f"Reconstructed {coord} at BPM {bpm_name} does not match the predicted "
            f"value within tolerance {tolerance:.1e} (max|residual|={max_residual:.3e}, "
            f"|state|={state_amplitude:.3e}, "
            f"residual={relative} of |state|; {branch})"
        )
        super().__init__(message)
        self.bpm_name = bpm_name
        self.coord = coord
        self.max_residual = max_residual
        self.state_amplitude = state_amplitude
        self.tolerance = tolerance
        self.records: list[dict[str, object]] = []


def _check_bpm_state_consistency(
    frame: pd.DataFrame,
    bpm_name: str,
    predicted_state: ACDipoleStateSeries,
    *,
    reject: bool = True,
) -> list[dict[str, object]]:
    """Check that the reconstructed BPM state is consistent with the predicted state.

    Returns one record per checked coordinate describing the verdict -- the
    residual, the tolerance applied and whether it passed -- so a caller can
    report *why* an acquisition was rejected, or plot the disagreement, instead
    of only learning that it was. The records are produced whether or not the
    check passes, and whether or not the escape hatch is set; raising is still
    the default behaviour on failure.

    Args:
        frame: Reconstructed-momentum DataFrame for a BPM.
        bpm_name: Name of the BPM.
        predicted_state: Predicted state at the BPM from the model.

    Raises:
        ValueError: If *bpm_name* has no data in *frame*.
        ACDipoleStateConsistencyError: If the reconstructed BPM state is not
            consistent with the predicted state.
    """
    bpm_frame = frame[frame["name"] == bpm_name]
    if bpm_frame.empty:
        raise ValueError(f"No data for BPM {bpm_name} in the reconstructed frame.")

    rel_tolerance = 0.10  # Relative tolerance used once |state| exceeds 1 mm
    records: list[dict[str, object]] = []
    for coord in ("x", "px"):
        reconstructed_value = bpm_frame[coord].values
        predicted_value = getattr(predicted_state, coord)
        max_residual = np.max(np.abs(reconstructed_value - predicted_value))
        state_amplitude = np.max(np.abs(predicted_value))
        tol = 1e-4 if state_amplitude < 1e-3 else rel_tolerance * state_amplitude
        records.append(
            {
                "bpm": bpm_name,
                "coord": coord,
                "max_residual": float(max_residual),
                "rms_residual": float(
                    np.sqrt(np.mean((reconstructed_value - predicted_value) ** 2))
                ),
                "state_amplitude": float(state_amplitude),
                "tolerance": float(tol),
                "passed": bool(max_residual <= tol),
            }
        )
        if max_residual > tol:
            if not reject:
                LOGGER.warning(
                    "ACD state-consistency verdict recorded without rejection: %s at BPM %s "
                    "max|residual|=%.3e vs tolerance %.1e (%.1f%% of |state|=%.3e)",
                    coord,
                    bpm_name,
                    max_residual,
                    tol,
                    100 * max_residual / state_amplitude if state_amplitude else float("inf"),
                    state_amplitude,
                )
                continue
            error = ACDipoleStateConsistencyError(
                bpm_name=bpm_name,
                coord=coord,
                max_residual=float(max_residual),
                state_amplitude=float(state_amplitude),
                tolerance=float(tol),
            )
            # The records travel with the rejection so a batch caller can build
            # the same table for rejected acquisitions as for accepted ones.
            error.records = records
            raise error
    return records


SIDE_CONVENTIONS = {"upstream": ("before", +1), "downstream": ("after", -1)}


def _fit_sides(
    data: pd.DataFrame,
    tws_bpm: pd.DataFrame,
    prepared: PreparedACDInputs,
    reference: OrbitReference,
    bpm_order: list[str],
) -> tuple[ACDipoleSide, ACDipoleSide]:
    """Each side's BPM state fitted from its N BPMs (absolute), on the turns both sides have."""
    estimate = prepared.n_bpm
    fitted = {
        label: fit_side_state(
            estimate,
            data=data,
            tws_bpm=tws_bpm,
            bpm_order=bpm_order,
            selection=prepared.selection,
            side=label,
            reference=reference,
            model=prepared.model,
        )
        for label in SIDE_CONVENTIONS
    }
    common = np.intersect1d(*(side.frame["turn"].to_numpy() for side in fitted.values()))
    LOGGER.info(
        "AC-dipole states from %d BPMs per side (%s maps) on %d turns",
        estimate.n_bpms,
        estimate.maps,
        len(common),
    )
    sides = []
    for label, side in fitted.items():
        keep = np.isin(side.frame["turn"].to_numpy(), common)
        marker_end, direction = SIDE_CONVENTIONS[label]
        sides.append(
            ACDipoleSide(
                label,
                marker_end,
                direction,
                getattr(prepared.selection, label),
                side.frame.loc[keep].reset_index(drop=True),
                state_jacobian={key: gain[:, keep] for key, gain in side.state_jacobian.items()},
                reading_variances=side.variances,
            )
        )
    return sides[0], sides[1]


def reconstruct_from_prepared(
    prepared: PreparedACDInputs,
    tws: pd.DataFrame,
    *,
    reference: OrbitReference,
    resolved_optics: ResolvedOptics | None = None,
) -> tfs.TfsDataFrame:
    """Reconstruct AC-dipole kicks for a given model twiss from prepared inputs.

    The optics-dependent half of the pipeline: removes the closed orbit,
    reconstructs BPM momenta, transports states to and from the AC-dipole marker
    (re-tracking through MAD-NG, so it stays correct when the lattice magnets
    have changed), and assembles the output. Safe to call repeatedly with
    different *tws* / *resolved_tws* for the same *prepared* data.

    Args:
        prepared: Output of :func:`prepare_ac_dipole_inputs`.
        tws: Model twiss for this reconstruction (optics + tune headers ``q1`` /
            ``q2``). Used for model optics and state transport.
        reference: Measured setting-zero positions and optional fitted angles. The
            positions are removed before reconstruction and restored in the
            returned physical state.
        resolved_optics: Optional resolved optics from
            :func:`tmom_recon.optics.resolve_optics`. When provided, its optics,
            uncertainty and variance columns (and tune headers) override the
            model values for BPM-pair selection and the initial ``px``/``py``
            estimate.

    Returns:
        A :class:`tfs.TfsDataFrame` with four long-form state row groups
        (upstream BPM, marker before, marker after, downstream BPM) and the wide
        per-turn summary in ``attrs["summary"]``.
    """
    model = prepared.model
    marker_name = prepared.marker_name
    selection = prepared.selection
    dpx_tune_frac = prepared.dpx_tune_frac
    dpy_tune_frac = prepared.dpy_tune_frac

    data = prepared.data.copy(deep=True)
    tws = tws.copy(deep=True)
    tws.index = tws.index.astype(str).str.upper()
    tws_bpm = tws.reindex(prepared.lattice_bpm_order)
    coupling = model_coupling(tws_bpm)
    tws_bpm[coupling.columns] = coupling
    if resolved_optics is not None:
        resolved = resolved_optics.tws.copy(deep=True)
        resolved.index = resolved.index.astype(str).str.upper()
        common = tws_bpm.index.intersection(resolved.index)
        for column in resolved.columns:
            if column in ACD_TWISS_OVERRIDE_COLUMNS or column.endswith(("_err", "_var")):
                tws_bpm.loc[common, column] = resolved.loc[common, column]
        for key in ("q1", "q2", "mu1_total_var", "mu2_total_var"):
            if key in getattr(resolved, "headers", {}):
                tws_bpm.headers[key] = resolved.headers[key]
    data = reference.subtract(data)

    bpm_order = [str(name) for name in tws_bpm.index]
    upstream_side, downstream_side = _fit_sides(data, tws_bpm, prepared, reference, bpm_order)

    summary = _merge_bpm_results(
        upstream_side.frame,
        downstream_side.frame,
    )
    turns = summary["turn"].to_numpy(dtype=float)
    if not np.array_equal(turns, np.round(turns)):
        raise ValueError("AC-dipole turn labels must be integers")

    fit = _fit_ac_dipole_from_frames(
        summary=summary,
        turns=turns,
        upstream_side=upstream_side,
        downstream_side=downstream_side,
        model=model,
        dpx_tune=dpx_tune_frac,
        dpy_tune=dpy_tune_frac,
    )
    result = _assemble_result_dataframe(summary.copy(deep=True), fit=fit, pt_est=model.pt)
    kick_jacobians = {
        plane: kick_jacobian(upstream_side, downstream_side, model, turns.astype(int), plane)
        for plane in PLANES
    }
    for plane, jacobian in kick_jacobians.items():
        result[f"dp{plane}_err_rad"] = kick_std(*jacobian)
    marker_before, marker_after = fit.cleaned_upstream, fit.cleaned_downstream
    dpx_fit, dpy_fit = fit.dpx_fit, fit.dpy_fit

    # Transport each side's marker state back to its BPM.
    cleaned_bpm_states: dict[str, ACDipoleStateSeries] = {}
    consistency_records: list[dict[str, object]] = []
    for side, cleaned_marker in (
        (upstream_side, marker_before),
        (downstream_side, marker_after),
    ):
        bpm_state = transport_marker_state_to_bpm(
            cleaned_marker.state,
            model,
            bpm_name=side.bpm,
            marker_name=marker_name,
            direction=-side.direction,
        )
        consistency_records.extend(
            _check_bpm_state_consistency(
                side.frame,
                side.bpm,
                bpm_state,
                reject=prepared.reject_inconsistent_state,
            )
        )
        cleaned_bpm_states[side.label] = bpm_state
        result[f"px_bpm_{side.label}_cleaned"] = bpm_state.px
        result[f"py_bpm_{side.label}_cleaned"] = bpm_state.py

    marker_rows = _build_marker_state_rows(
        turns=turns,
        model=model,
        marker_states=[(upstream_side, marker_before), (downstream_side, marker_after)],
    )

    metadata = _build_output_metadata(
        marker_name=marker_name,
        selection=selection,
        dpx_fit=dpx_fit,
        dpy_fit=dpy_fit,
        pt_used=model.pt,
    )

    tfs_headers = {f"ACD_{k.removeprefix('acd_').upper()}": v for k, v in metadata.items()}

    state_rows = pd.concat(
        [
            _build_bpm_state_rows(
                upstream_side,
                turns=turns,
                cleaned_bpm_state=cleaned_bpm_states[upstream_side.label],
            ),
            marker_rows,
            _build_bpm_state_rows(
                downstream_side,
                turns=turns,
                cleaned_bpm_state=cleaned_bpm_states[downstream_side.label],
            ),
        ],
        ignore_index=True,
        sort=False,
    )

    if state_rows.duplicated(["name", "turn"]).any():
        duplicates = state_rows.loc[
            state_rows.duplicated(["name", "turn"], keep=False), ["name", "turn"]
        ]
        raise ValueError(f"AC-dipole output contains duplicate (name, turn) rows:\n{duplicates}")

    result_out = tfs.TfsDataFrame(
        state_rows.sort_values(["turn", "row_type", "name"]).reset_index(drop=True),
        headers=tfs_headers,
    )

    result_out.attrs.update(metadata)
    result_out.attrs[SUMMARY_ATTR_NAME] = result
    result_out.attrs["acd_state_consistency"] = consistency_records
    result_out.attrs["qx_drive"] = dpx_tune_frac
    result_out.attrs["qy_drive"] = dpy_tune_frac
    result_out.attrs["dpx_fit"] = dataclasses.asdict(dpx_fit)
    result_out.attrs["dpy_fit"] = dataclasses.asdict(dpy_fit)
    # Unregularised marker estimates, for diagnostics only.
    result_out.attrs["raw_marker_states"] = _build_marker_state_rows(
        turns=turns,
        model=model,
        marker_states=[
            (upstream_side, fit.raw_upstream),
            (downstream_side, fit.raw_downstream),
        ],
    )
    result_out.attrs["kick_jacobian"] = kick_jacobians
    result_out.attrs["dpx_r2"] = fit.dpx_r2
    result_out.attrs["dpy_r2"] = fit.dpy_r2

    return result_out


def _calculate_ac_dipole_momentum(
    orig_data: pd.DataFrame,
    tws: pd.DataFrame,
    *,
    ac_dipole_marker: str,
    model: ACDipoleMadDriver,
    dpx_tune: float,
    dpy_tune: float,
    bpm_upstream: str | None = None,
    bpm_downstream: str | None = None,
    reject_inconsistent_state: bool = True,
    n_bpm: NBpmEstimate = DEFAULT_N_BPM,
    reference: OrbitReference,
    resolved_optics: ResolvedOptics | None = None,
) -> tfs.TfsDataFrame:
    """Reconstruct AC-dipole kicks and constrained BPM momenta in one pass.

    Thin wrapper that runs :func:`prepare_ac_dipole_inputs` once and then
    :func:`reconstruct_from_prepared`. Use those two directly when the same
    measurement data must be reconstructed repeatedly for different model
    twisses (see :class:`tmom_recon.reconstruction.ACDipolePzGenerator`).

    Args:
        orig_data: Turn-by-turn BPM measurement DataFrame with columns
            ``name, turn, x, y`` and optionally ``var_x, var_y``.
        tws: Model Twiss DataFrame indexed by element name with optics columns
            and tune headers ``q1`` / ``q2``.
        ac_dipole_marker: Lattice element name at which the kick is modelled.
        model: MAD-NG driver used for state transport and Jacobian computation.
        dpx_tune: Horizontal driven tune (integer or fractional; fractional part
            is used and folded into ``(0, 0.5)``).
        dpy_tune: Vertical driven tune.
        bpm_upstream: Optional explicit upstream BPM name. Closest upstream BPM
            is selected automatically when omitted.
        bpm_downstream: Optional explicit downstream BPM name.
        reject_inconsistent_state: See :func:`prepare_ac_dipole_inputs`.
        n_bpm: See :class:`PreparedACDInputs`.
        reference: Measured orbit-zero reconstruction frame.
        resolved_optics: Optional resolved optics from
            :func:`tmom_recon.optics.resolve_optics`. When provided, its optics,
            uncertainty and variance columns (and tune headers) override the
            model values for BPM-pair selection and the initial ``px``/``py``
            estimate.

    Returns:
        A :class:`tfs.TfsDataFrame` with four long-form state row groups:
        upstream BPM, marker before, marker after, and downstream BPM.
        The wide per-turn summary is stored in ``attrs["summary"]``.
    """
    prepared = prepare_ac_dipole_inputs(
        orig_data,
        tws,
        ac_dipole_marker=ac_dipole_marker,
        model=model,
        dpx_tune=dpx_tune,
        dpy_tune=dpy_tune,
        bpm_upstream=bpm_upstream,
        bpm_downstream=bpm_downstream,
        reject_inconsistent_state=reject_inconsistent_state,
        n_bpm=n_bpm,
    )
    return reconstruct_from_prepared(
        prepared,
        tws,
        reference=reference,
        resolved_optics=resolved_optics,
    )


__all__ = [
    "PreparedACDInputs",
    "prepare_ac_dipole_inputs",
    "reconstruct_from_prepared",
]
