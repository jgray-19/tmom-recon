"""Focused all-BPM and AC-dipole momentum reconstruction workflows."""

from __future__ import annotations

from typing import TYPE_CHECKING

from tmom_recon.acd.integration import ACDipoleConfig, resolve_ac_dipole_config
from tmom_recon.acd.reconstruction import reconstruct_ac_dipole
from tmom_recon.data.checks import validate_input
from tmom_recon.model import ModelDetails, resolve_model_details
from tmom_recon.optics import ModelOpticsErrors, OpticsInput, resolve_optics
from tmom_recon.orbit_reference import build_orbit_reference
from tmom_recon.physics.transverse import reconstruct_momenta

if TYPE_CHECKING:  # pragma: no cover - typing helpers only
    import pandas as pd
    import tfs


__all__ = [
    "ACDipoleConfig",
    "ModelDetails",
    "ModelOpticsErrors",
    "OpticsInput",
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
    return reconstruct_ac_dipole(
        data,
        resolved_acd.optics_tws,
        config=resolved_acd.config,
        model=resolved_acd.model,
        reference=reference,
        resolved_optics=resolved_optics,
    )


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
    *,
    dpp: float,
):
    return resolve_optics(
        optics_tws=tws,
        zero_tws=zero_tws,
        optics=optics,
        model_errors=model_errors,
        bpm_names=_names(data),
        dpp=dpp,
    )


def _dpp(accelerator, pt: float) -> float:
    """dp/p of *pt* (MAD-NG's own conversion); the model betas need it."""
    return float(accelerator.pt2dp(pt)) if pt else 0.0
