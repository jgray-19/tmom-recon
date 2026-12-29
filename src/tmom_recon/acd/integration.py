"""Integration helpers for generated-model AC-dipole reconstruction.

The AC-dipole layer generates two models: an undriven transport model that keeps the marker in place,
and a driven optics model with the AC dipole installed.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from .madng_driver import ACDipoleMadDriver
from .n_bpm import DEFAULT_N_BPM, NBpmEstimate
from .reconstruction import SUMMARY_ATTR_NAME

if TYPE_CHECKING:
    import pandas as pd

    from tmom_recon.model import ModelDetails


__all__ = [
    "ACDipoleConfig",
    "ResolvedACDipoleConfig",
    "apply_precomputed_ac_dipole_bpm_overrides",
    "resolve_ac_dipole_config",
]


@dataclass(frozen=True)
class ACDipoleConfig:
    """Driven AC-dipole settings layered on generated model details.

    ACD reconstruction always uses the generated orbit at the model ``pt``.

    ``reject_inconsistent_state`` (default ``True``) raises
    :class:`~tmom_recon.acd.reconstruction.ACDipoleStateConsistencyError` for an
    acquisition whose reconstructed BPM state disagrees with the model -- drop
    that acquisition rather than widen the tolerance. ``False`` only logs, and
    the caller must then check ``attrs["acd_state_consistency"]`` itself.

    ``n_bpm`` sets how each side's BPM state is fitted
    (:class:`~tmom_recon.acd.n_bpm.NBpmEstimate`; default: the BPM and its pi/2
    neighbour, optics maps).
    """

    ac_dipole_marker: str
    driven_tunes: tuple[float, float]
    bpm_upstream: str | None = None
    bpm_downstream: str | None = None
    reject_inconsistent_state: bool = True
    n_bpm: NBpmEstimate = DEFAULT_N_BPM


@dataclass(frozen=True)
class ResolvedACDipoleConfig:
    """Generated ACD model inputs with explicitly separate twisses and models.

    Two models are needed: ``install_ac_dipole`` *replaces and removes* the
    AC-dipole element, which is the transport anchor, so the driven optics cannot
    come from the transport model.

    Attributes:
        config: The :class:`ACDipoleConfig` this was resolved from.
        model: Undriven MAD-NG driver used for state transport (AC-dipole element
            intact).
        optics_tws: Driven, off-momentum optics twiss.
        closed_orbit_tws: Undriven, ``dp/p=0`` reference/dispersion twiss.
    """

    config: ACDipoleConfig
    model: ACDipoleMadDriver
    optics_tws: pd.DataFrame
    closed_orbit_tws: pd.DataFrame


def resolve_ac_dipole_config(
    model_details: ModelDetails, config: ACDipoleConfig
) -> ResolvedACDipoleConfig:
    """Generate the undriven transport model and a separate driven optics model.

    The undriven ``dp/p=0`` orbit and off-momentum transport twisses are taken
    from the transport model; driven optics come from a second model with the
    AC dipole installed. They cannot be collapsed without changing the physical
    expansion point of the transport map.
    """
    tracking_model = ACDipoleMadDriver(
        accelerator=model_details.accelerator,
        pt=model_details.pt,
        observed_elements=config.ac_dipole_marker,
        magnet_strengths=model_details.magnet_strengths,
        install_ac_dipole_markers=True,
        machine_state=model_details.machine_state,
    )
    closed_orbit_tws = tracking_model.run_twiss(observe=1, coupling=True, chrom=True, deltap=0.0)
    optics_model = ACDipoleMadDriver(
        accelerator=model_details.accelerator,
        pt=model_details.pt,
        observed_elements=config.ac_dipole_marker,
        magnet_strengths=model_details.magnet_strengths,
        install_ac_dipole_markers=True,
        machine_state=model_details.machine_state,
    )
    natural = optics_model.run_twiss(observe=0, coupling=True, chrom=True, pt=optics_model.pt)
    lens_tunes = (float(natural.headers["q1"] % 1.0), float(natural.headers["q2"] % 1.0))
    # install_ac_dipole takes an explicit deltap (its own API, not a twiss
    # closed-orbit search), so the pt -> dp/p conversion is still required here.
    optics_model.install_ac_dipole(
        nat_tunes=lens_tunes,
        drv_tunes=(float(config.driven_tunes[0]), float(config.driven_tunes[1])),
        deltap=optics_model.accelerator.pt2dp(optics_model.pt),
    )
    optics_tws = optics_model.run_twiss(
        observe=1,
        coupling=True,
        chrom=True,
        pt=optics_model.pt,
    )
    return ResolvedACDipoleConfig(
        config=config,
        model=tracking_model,
        optics_tws=optics_tws,
        closed_orbit_tws=closed_orbit_tws,
    )


def apply_precomputed_ac_dipole_bpm_overrides(
    result: pd.DataFrame,
    acd_result: pd.DataFrame,
) -> pd.DataFrame:
    """Patch ``px``/``py`` for the BPMs adjacent to the AC dipole."""
    bpm_upstream = acd_result.attrs["bpm_upstream"]
    bpm_downstream = acd_result.attrs["bpm_downstream"]

    out = result.copy(deep=True)
    out.attrs["ac_dipole_marker"] = acd_result.attrs["acd_marker"]
    out.attrs["ac_dipole_bpm_upstream"] = bpm_upstream
    out.attrs["ac_dipole_bpm_downstream"] = bpm_downstream

    summary = acd_result.attrs[SUMMARY_ATTR_NAME]
    for bpm_name, px_col, py_col in (
        (bpm_upstream, "px_bpm_upstream_cleaned", "py_bpm_upstream_cleaned"),
        (bpm_downstream, "px_bpm_downstream_cleaned", "py_bpm_downstream_cleaned"),
    ):
        # Tracking and MAD-NG preserve the same BPM identity but not necessarily
        # its spelling.  The all-BPM result commonly retains Xsuite's lower-case
        # monitor name while the ACD model returns MAD-NG's upper-case name.
        # Match the physical BPM identity, otherwise the barrier deliberately
        # leaves these two rows undefined and the successfully reconstructed ACD
        # estimate is never installed.
        mask = out["name"].astype(str).str.upper() == str(bpm_name).upper()
        if not mask.any():
            continue
        side = (
            summary[["turn", px_col, py_col]]
            .rename(columns={px_col: "px", py_col: "py"})
            .set_index("turn")
        )
        turns = out.loc[mask, "turn"].to_numpy()
        out.loc[mask, "px"] = side.reindex(turns)["px"].to_numpy(dtype=float)
        out.loc[mask, "py"] = side.reindex(turns)["py"].to_numpy(dtype=float)
    return out
