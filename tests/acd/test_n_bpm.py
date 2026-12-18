"""AC-dipole marker states from N BPMs per side (:mod:`tmom_recon.acd.n_bpm`).

1. Two BPMs per plane are each window BPM and its pi/2 neighbour.
2. Optics and model maps on noise-free PSB tracking reproduce the tracked marker
   states, on and off momentum.
3. With BPM noise, 8 BPMs per side give a smaller kick error than 2, and the
   propagated kick uncertainty matches the observed one.
4. In a coupled model, ``model_coupling`` gives the RDTs of the one-turn-map
   decomposition (converted by ``optics_functions``), and the optics maps built
   from them reproduce the tracked maps.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import tfs
from pymadng_utils.mad import AcceleratorMadInterface

from tests.psb_tracking import ACD_ELEMENT, DRIVEN_TUNES
from tmom_recon import ACDipoleConfig, ModelDetails, calculate_acd_pz
from tmom_recon.acd.n_bpm import NBpmEstimate, model_coupling, optics_maps, side_readings
from tmom_recon.lattice.core import inject_noise_xy
from tmom_recon.physics.bpm_phases import (
    next_bpm_to_pi_2,
    phase_advance_matrix_from_tws,
    prev_bpm_to_pi_2,
)

pytestmark = [pytest.mark.integration, pytest.mark.slow]

COORDS = ("x", "px", "y", "py")
# Noise-free xsuite data vs MAD-NG maps; achieved worst over N, dp and sides
# (2026-12-05): x 9.6e-9, px 1.7e-9, y 7.1e-9, py 1.4e-9 (the two-BPM floor).
CLEAN_MAX_ERROR = {"x": 2e-8, "px": 4e-9, "y": 1.5e-8, "py": 3e-9}
NOISE_STD = 1.5e-4
NOISE_SEED = 3
# Kick rms error N=8 / N=2: 0.507 (2026-12-05).
NOISE_RATIO_MAX = 0.55
# Observed / propagated kick noise: 0.979-1.008; 1000 turns give ~2.2 % per rms.
KICK_STD_RTOL = 0.07
TILTS = {"BR.QFO11": 4e-3, "BR.QDE3": -3e-3, "BR.QFO62": 5e-3, "BR.QDE9": 2e-3}
MAP_RTOL = 1e-6
WINDOW = ("BR3.BPM2L3", "BR3.BPM3L3")
# Off-diagonal blocks of a decoupled one-turn map from 1e-6 central differences:
# worst 5.7e-9 (2026-12-18); the error scales as FD_STEP**2 (8e-8 at 1e-5).
FD_STEP = 1e-6
BLOCK_TOL = 1e-8
# model_coupling vs the one-turn-map RDTs: worst 1.5e-9 (2026-12-05).
RDT_ATOL = 5e-9


def _bpm_data(setup) -> pd.DataFrame:
    data = setup.measurement.data
    return data.loc[data["name"].isin(setup.measurement.bpm_names)].copy(deep=True)


def _zero_orbit(accelerator) -> pd.DataFrame:
    interface = AcceleratorMadInterface(accelerator)
    interface.enable_quadrupole_fringe()
    interface.disable_dipole_fshift()
    interface.observe()
    return interface.run_twiss(deltap=0.0, coupling=True)[["x", "y"]]


def _reconstruct(setup, data, n_bpm, *, reject: bool = True):
    accelerator = setup.machine.accelerator
    return calculate_acd_pz(
        data,
        ModelDetails(accelerator=accelerator, pt=setup.measurement.pt, dipole_fshift=False),
        ACDipoleConfig(
            ac_dipole_marker=ACD_ELEMENT,
            driven_tunes=DRIVEN_TUNES,
            reject_inconsistent_state=reject,
            n_bpm=n_bpm,
        ),
        closed_orbit_at_zero=_zero_orbit(accelerator),
        orbit_mode="dynamic",
    )


def _marker_errors(result, truth: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Raw marker state minus truth per row type, indexed by turn."""
    raw = result.attrs["raw_marker_states"]
    names = truth["name"].astype(str).str.upper()
    errors = {}
    for row_type, rows in raw.groupby("row_type"):
        marker = str(rows["name"].iat[0]).upper()
        true = truth.loc[names == marker].set_index("turn")[list(COORDS)]
        errors[row_type] = rows.set_index("turn")[list(COORDS)] - true.reindex(rows["turn"])
    return errors


def _twiss(model) -> pd.DataFrame:
    twiss = model.run_twiss(observe=1, coupling=True)
    twiss.index = twiss.index.astype(str).str.upper()
    return twiss


def test_two_bpms_are_the_pi_2_pair(psb_tracking_setup) -> None:
    setup = psb_tracking_setup(0.0)
    bpms = list(setup.measurement.bpm_names)
    tws = _twiss(setup.machine.madng_model).loc[bpms]
    tws.headers = _twiss(setup.machine.madng_model).headers
    upstream, downstream = WINDOW
    for own, other, step, search in (
        (upstream, downstream, -1, prev_bpm_to_pi_2),
        (downstream, upstream, 1, next_bpm_to_pi_2),
    ):
        readings = side_readings(tws, bpms, own, other, step=step, n_bpms=2)
        for plane, (mu, q) in (("x", ("mu1", "q1")), ("y", ("mu2", "q2"))):
            matrix = phase_advance_matrix_from_tws(tws[mu], tws.headers[q], forward=step == 1)
            expected = search(matrix).iloc[:, 0].loc[own]
            assert [name for name, p, _ in readings[2:] if p == plane] == [expected]


@pytest.mark.parametrize("delta_p", [0.0, 1e-3])
@pytest.mark.parametrize("n_bpms", [2, 4, 8])
@pytest.mark.parametrize("maps", ["optics", "model"])
def test_marker_states_reproduce_tracking(psb_tracking_setup, maps, n_bpms, delta_p) -> None:
    setup = psb_tracking_setup(delta_p)
    result = _reconstruct(setup, _bpm_data(setup), NBpmEstimate(n_bpms, maps))
    for row_type, error in _marker_errors(result, setup.measurement.data).items():
        assert error.notna().all().all(), row_type
        for coord, limit in CLEAN_MAX_ERROR.items():
            worst = float(error[coord].abs().max())
            assert worst < limit, f"{row_type} {coord}: {worst:.2e} >= {limit:.0e}"


def test_more_bpms_reduce_the_kick_noise(psb_tracking_setup) -> None:
    setup = psb_tracking_setup(0.0)
    noisy = inject_noise_xy(_bpm_data(setup), np.random.default_rng(NOISE_SEED), NOISE_STD)
    rms = {}
    for n_bpms in (2, 8):
        # The two-BPM state trips the guard at this noise too (x at BPM2L3, 20 %).
        result = _reconstruct(setup, noisy, NBpmEstimate(n_bpms), reject=False)
        errors = _marker_errors(result, setup.measurement.data)
        kick = errors["marker_after"] - errors["marker_before"]
        rms[n_bpms] = float(np.sqrt(np.nanmean(kick[["px", "py"]].to_numpy() ** 2)))
        summary = result.attrs["summary"]
        for plane in ("x", "y"):
            observed = float(np.sqrt(np.nanmean(kick[f"p{plane}"].to_numpy() ** 2)))
            predicted = float(np.sqrt(np.mean(summary[f"dp{plane}_err_rad"] ** 2)))
            assert abs(observed / predicted - 1) < KICK_STD_RTOL, (n_bpms, plane, observed)
    assert rms[8] < NOISE_RATIO_MAX * rms[2], rms


def _one_turn_maps(model, bpms: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """4x4 maps ring start -> each BPM and the one-turn map at the start (central differences)."""
    step = FD_STEP
    probes = np.zeros((9, 4))
    for k in range(4):
        probes[1 + 2 * k, k], probes[2 + 2 * k, k] = step, -step
    model.mad.send(
        """
local states = py:recv()
local X0 = {}
for i = 1, states.nrow do
    X0[i] = { x=states:get(i, 1), px=states:get(i, 2), y=states:get(i, 3),
              py=states:get(i, 4), t=0, pt=0 }
end
local tbl, flw = track { sequence=loaded_sequence, X0=X0, nturn=1, observe=1, save=true }
local out = MAD.matrix(#tbl + flw.npar, 6)
for i = 1, #tbl do
    out:set(i, 1, 1) out:set(i, 2, tbl.id[i])
    out:set(i, 3, tbl.x[i]) out:set(i, 4, tbl.px[i]) out:set(i, 5, tbl.y[i]) out:set(i, 6, tbl.py[i])
end
for i = 1, flw.npar do
    local p = flw[i]
    out:set(#tbl + i, 1, 2) out:set(#tbl + i, 2, p.id)
    out:set(#tbl + i, 3, p.x) out:set(#tbl + i, 4, p.px) out:set(#tbl + i, 5, p.y) out:set(#tbl + i, 6, p.py)
end
local names = {}
for i = 1, #tbl do names[i] = tbl.ename[i] end
py:send(out)
py:send(names, true)
"""
    ).send(probes)
    rows = np.asarray(model.mad.recv(), dtype=float)
    names = np.array([str(n).upper() for n in model.mad.recv()] + [""] * 9)

    def jacobian(block: np.ndarray) -> np.ndarray:
        by_id = block[np.argsort(block[:, 1])][:, 2:]
        return (by_id[1::2] - by_id[2::2]).T / (2 * step)

    maps = np.array([jacobian(rows[(names == bpm) & (rows[:, 0] == 1)][:9]) for bpm in bpms])
    return maps, jacobian(rows[rows[:, 0] == 2])


def _sagan_rubin(t: np.ndarray) -> dict[str, float]:
    """Coupling matrix and mode optics of the one-turn map *t* (Sagan & Rubin, PRSTAB 2, 074001)."""
    m, mm, n, nn = t[:2, :2], t[:2, 2:], t[2:, :2], t[2:, 2:]
    adj_n = np.array([[n[1, 1], -n[0, 1]], [-n[1, 0], n[0, 0]]])
    h = mm + adj_n
    trace_diff = np.trace(m) - np.trace(nn)
    root = np.sqrt(trace_diff**2 + 4 * np.linalg.det(h))
    gamma = np.sqrt(0.5 + 0.5 * abs(trace_diff) / root)
    c = -h * np.sign(trace_diff) / (gamma * root)
    adj_c = np.array([[c[1, 1], -c[0, 1]], [-c[1, 0], c[0, 0]]])
    v = np.block([[gamma * np.eye(2), c], [-adj_c, gamma * np.eye(2)]])
    u = np.linalg.inv(v) @ t @ v
    assert np.abs(u[:2, 2:]).max() < BLOCK_TOL and np.abs(u[2:, :2]).max() < BLOCK_TOL
    optics = {}
    for label, block in (("a", u[:2, :2]), ("b", u[2:, 2:])):
        sin_mu = np.sign(block[0, 1]) * np.sqrt(1 - (np.trace(block) / 2) ** 2)
        optics[f"beta_{label}"] = block[0, 1] / sin_mu
        optics[f"alpha_{label}"] = (block[0, 0] - block[1, 1]) / (2 * sin_mu)
    return {**optics, "gamma": gamma, "c": c}


@pytest.fixture(scope="module")
def coupled_model(psb_tracking_setup):
    model = psb_tracking_setup(0.0).machine.madng_model
    for name, tilt in TILTS.items():
        model.mad.send(f"loaded_sequence['{name}'].tilt = {tilt!r}")
    yield model
    for name in TILTS:
        model.mad.send(f"loaded_sequence['{name}'].tilt = 0")


def test_model_coupling_reproduces_a_coupled_model(coupled_model, psb_tracking_setup) -> None:
    from optics_functions.coupling import coupling_via_cmatrix

    model = coupled_model
    bpms = list(psb_tracking_setup(0.0).measurement.bpm_names)
    twiss = _twiss(model)
    to_bpm, one_turn = _one_turn_maps(model, bpms)
    optics = pd.DataFrame(
        [_sagan_rubin(m @ one_turn @ np.linalg.inv(m)) for m in to_bpm], index=bpms
    )
    # optics_functions takes R = adj(C) / gamma.
    adj = np.array([[[c[1, 1], -c[0, 1]], [-c[1, 0], c[0, 0]]] for c in optics["c"]])
    r = adj / optics["gamma"].to_numpy()[:, None, None]
    reference = coupling_via_cmatrix(
        pd.DataFrame(
            {
                "BETX": optics["beta_a"],
                "BETY": optics["beta_b"],
                "ALFX": optics["alpha_a"],
                "ALFY": optics["alpha_b"],
                **{f"R{i + 1}{j + 1}": r[:, i, j] for i in range(2) for j in range(2)},
            },
            index=optics.index,
        )
    )
    assert np.abs(reference["F1001"]).max() > 1e-3, "model is not coupled"

    tws = twiss.loc[bpms].copy()
    tws = tfs.TfsDataFrame(tws, headers=twiss.headers)
    coupling = model_coupling(tws)
    tws[coupling.columns] = coupling
    for rdt in ("F1001", "F1010"):
        ours = coupling[f"{rdt.lower()}r"] + 1j * coupling[f"{rdt.lower()}i"]
        error = np.abs(reference[rdt].to_numpy() - ours.to_numpy()).max()
        assert error < RDT_ATOL, rdt

    upstream, downstream = WINDOW
    for own, other, step in ((upstream, downstream, -1), (downstream, upstream, 1)):
        start = bpms.index(own)
        count = (bpms.index(other) - start) * step % len(bpms) - 1
        indices = [(start + step * k) % len(bpms) for k in range(1, count + 1)]
        names = [bpms[i] for i in indices]
        offsets = np.array([step if (i - start) * step < 0 else 0 for i in indices])
        predicted = optics_maps(tws, own, names, offsets)
        _, tracked, _ = model.position_maps(own, names, np.zeros(4), direction=step)
        np.testing.assert_allclose(predicted, tracked, rtol=MAP_RTOL, atol=MAP_RTOL * 10)
