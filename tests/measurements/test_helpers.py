"""Kick trimming, reconstruction frames, BPM noise weighting and pt conversion."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import tfs
from pymadng_utils.physics import beta_from_energy, dp2pt

from tmom_recon.measurements.noise import assign_bpm_variances, load_bpm_noise_table
from tmom_recon.measurements.preprocessing import trim_measurement_to_kick
from tmom_recon.measurements.reconstruction import _machine_deltap_to_pt
from tmom_recon.measurements.reference import reconstruction_frame
from tmom_recon.measurements.variances import assign_known_noise_variances

BPMS = ["BR3.BPM1L3", "BR3.BPM2L3", "BR3.BPM3L3"]


def _kicked_data(kick_turn: int = 5, n_turns: int = 8) -> pd.DataFrame:
    """BPM2 and BPM3 see the kick on ``kick_turn``; BPM1, upstream of the kicker, does not."""
    rows = []
    for turn in range(1, n_turns + 1):
        for bpm in BPMS:
            kicked = turn > kick_turn or (turn == kick_turn and bpm != BPMS[0])
            x = (2e-3 if bpm == BPMS[1] else 1e-3) if kicked else 0.0
            rows.append({"name": bpm, "turn": turn, "x": x, "y": 0.0})
    return pd.DataFrame(rows)


def _twiss() -> pd.DataFrame:
    return pd.DataFrame({"s": [10.0, 20.0, 30.0]}, index=BPMS)


def test_trim_starts_at_the_kick_and_drops_upstream_readings_of_that_turn() -> None:
    data = _kicked_data()
    trimmed = trim_measurement_to_kick(data, _twiss(), n_turns_free=4)

    assert trimmed["turn"].min() == 1
    assert trimmed["turn"].max() == 4
    assert list(trimmed.loc[trimmed["turn"] == 1, "name"]) == BPMS[1:]
    np.testing.assert_array_equal(trimmed["x"], data.loc[data["turn"] >= 5, "x"].iloc[1:])


def test_trim_keeps_data_that_already_starts_at_the_kicker() -> None:
    data = _kicked_data()
    trimmed = trim_measurement_to_kick(data, _twiss(), kicker_name=BPMS[0].lower())

    pd.testing.assert_frame_equal(trimmed, data)


@pytest.mark.parametrize(("planes", "mode"), [((), "absolute"), (("Y", "x"), "dynamic")])
def test_reconstruction_frame_selects_the_orbit_mode(planes: tuple[str, ...], mode: str) -> None:
    orbit = pd.DataFrame({"name": BPMS, "X": [1e-3] * 3, "Y": [2e-3] * 3})
    frame = reconstruction_frame(orbit, dynamic_planes=planes)

    assert frame.orbit_mode == mode
    assert list(frame.closed_orbit_at_zero.index) == BPMS
    np.testing.assert_array_equal(frame.closed_orbit_at_zero.to_numpy(), [[1e-3, 2e-3]] * 3)


@pytest.mark.parametrize(
    ("planes", "message"), [(("z",), "Unknown dynamic plane"), (("x",), "not supported")]
)
def test_reconstruction_frame_rejects_unusable_planes(
    planes: tuple[str, ...], message: str
) -> None:
    orbit = pd.DataFrame({"name": BPMS, "x": [0.0] * 3, "y": [0.0] * 3})
    with pytest.raises(ValueError, match=message):
        reconstruction_frame(orbit, dynamic_planes=planes)


def test_bpm_variances_come_from_the_noise_table_and_bad_bpms_get_no_weight() -> None:
    table = load_bpm_noise_table("PSB").set_index("name")
    data = pd.DataFrame({"name": [name.lower() for name in BPMS] * 2})

    weighted = assign_bpm_variances(data, "psb", bad_bpms=[BPMS[2].lower()])

    assert list(weighted["name"]) == BPMS * 2
    for bpm in BPMS[:2]:
        rows = weighted[weighted["name"] == bpm]
        np.testing.assert_allclose(rows["var_x"], table.loc[bpm, "Horizontal_STD"] ** 2)
        np.testing.assert_allclose(rows["var_y"], table.loc[bpm, "Vertical_STD"] ** 2)
    assert np.isinf(weighted.loc[weighted["name"] == BPMS[2], ["var_x", "var_y"]]).all(axis=None)


def test_zero_noise_gives_infinite_variance_and_lhc_drops_bpmcs(tmp_path) -> None:
    noise_file = tmp_path / "noise.txt"
    noise_file.write_text("name x y\nBPM.1 0 0.1\n")
    data = pd.DataFrame({"name": ["BPM.1", "BPMCS.1"]})

    weighted = assign_bpm_variances(data, "lhc", noise_file=noise_file)

    assert list(weighted["name"]) == ["BPM.1"]
    assert np.isinf(weighted["var_x"].iloc[0])
    assert weighted["var_y"].iloc[0] == pytest.approx(1e-8, rel=1e-12)


def test_noise_weighting_refuses_unknown_inputs() -> None:
    with pytest.raises(ValueError, match="Unsupported accelerator_type"):
        load_bpm_noise_table("sps")
    with pytest.raises(ValueError, match="No noise variance found"):
        assign_bpm_variances(pd.DataFrame({"name": ["NOT.A.BPM"]}), "psb")
    with pytest.raises(ValueError, match="'name' column"):
        assign_bpm_variances(pd.DataFrame({"x": [0.0]}), "psb")
    with pytest.raises(ValueError, match="'name' column"):
        assign_known_noise_variances(pd.DataFrame({"x": [0.0]}), [], nan_variance_patterns="BPM")


def test_nan_variance_patterns_keep_unlisted_bpms_in_order() -> None:
    data = pd.DataFrame({"name": [BPMS[0], "NOT.A.BPM", BPMS[1]]})

    weighted = assign_known_noise_variances(
        data, [], nan_variance_patterns=["", "not\\."], accelerator_type="psb"
    )

    assert list(weighted["name"]) == list(data["name"])
    assert list(weighted["var_x"].isna()) == [False, True, False]
    assert list(weighted["var_y"].isna()) == [False, True, False]


def test_machine_deltap_uses_the_beam_beta_from_the_twiss_headers() -> None:
    deltap = 1e-3
    from_beta = tfs.TfsDataFrame(headers={"BETA": 0.5})
    from_energy = tfs.TfsDataFrame(headers={"ENERGY": 1.098})

    assert _machine_deltap_to_pt(None, from_beta) == 0.0
    assert _machine_deltap_to_pt(deltap, from_beta) == dp2pt(deltap, 0.5)
    assert _machine_deltap_to_pt(deltap, from_energy) == dp2pt(
        deltap, beta_from_energy(1.098, particle="proton")
    )
    assert _machine_deltap_to_pt(deltap, pd.DataFrame()) == dp2pt(deltap)
