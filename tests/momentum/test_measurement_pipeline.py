from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import tfs
from pymadng_utils.accelerators import LHC
from pymadng_utils.mad import AcceleratorMadInterface

from tmom_recon import OpticsInput, build_twiss_from_measurements
from tmom_recon.optics import resolve_optics

SEQUENCES = Path(__file__).parents[1] / "data" / "sequences"
#: Largest difference between the two twisses, over the largest value of the column.
RTOL_TWISS = 1e-7


def _write_measurement_file(
    path: Path, data: dict[str, list[object]], headers: dict[str, float]
) -> None:
    frame = tfs.TfsDataFrame(pd.DataFrame(data), headers=headers)
    tfs.write(path, frame, save_index=False)


def _build_measurement_folder(measurement_dir: Path) -> None:
    names = ["BPM1", "BPM2", "BPM3"]
    names2 = ["BPM2", "BPM3", "BPM1"]
    s = [0.0, 10.0, 20.0]
    headers = {"Q1": 0.7, "Q2": 0.8}

    _write_measurement_file(
        measurement_dir / "beta_amplitude_x.tfs",
        {
            "NAME": names,
            "S": s,
            "BETX": [11.0, 12.0, 13.0],
            "ERRBETX": [0.1, 0.1, 0.1],
            "ALFX": [1.1, 1.2, 1.3],
            "ERRALFX": [0.01, 0.01, 0.01],
        },
        headers,
    )
    _write_measurement_file(
        measurement_dir / "beta_amplitude_y.tfs",
        {
            "NAME": names,
            "S": s,
            "BETY": [21.0, 22.0, 23.0],
            "ERRBETY": [0.1, 0.1, 0.1],
            "ALFY": [2.1, 2.2, 2.3],
            "ERRALFY": [0.01, 0.01, 0.01],
        },
        headers,
    )
    _write_measurement_file(
        measurement_dir / "phase_x.tfs",
        {
            "NAME": names,
            "NAME2": names2,
            "PHASEX": [0.2, 0.3, 0.2],
            "ERRPHASEX": [0.01, 0.01, 0.01],
        },
        headers,
    )
    _write_measurement_file(
        measurement_dir / "phase_y.tfs",
        {
            "NAME": names,
            "NAME2": names2,
            "PHASEY": [0.15, 0.25, 0.2],
            "ERRPHASEY": [0.01, 0.01, 0.01],
        },
        headers,
    )
    _write_measurement_file(
        measurement_dir / "orbit_x.tfs",
        {"NAME": names, "S": s, "X": [0.0, 0.0, 0.0], "ERRX": [1e-4, 1e-4, 1e-4]},
        headers,
    )
    _write_measurement_file(
        measurement_dir / "orbit_y.tfs",
        {"NAME": names, "S": s, "Y": [0.0, 0.0, 0.0], "ERRY": [1e-4, 1e-4, 1e-4]},
        headers,
    )
    _write_measurement_file(
        measurement_dir / "dispersion_x.tfs",
        {
            "NAME": names,
            "S": s,
            "DX": [1.0, 2.0, 3.0],
            "DPX": [0.1, 0.2, 0.3],
            "ERRDX": [0.01, 0.01, 0.01],
            "ERRDPX": [0.001, 0.001, 0.001],
        },
        headers,
    )
    _write_measurement_file(
        measurement_dir / "dispersion_y.tfs",
        {
            "NAME": names,
            "S": s,
            "DY": [0.4, 0.5, 0.6],
            "DPY": [0.04, 0.05, 0.06],
            "ERRDY": [0.01, 0.01, 0.01],
            "ERRDPY": [0.001, 0.001, 0.001],
        },
        headers,
    )


def _build_model_twiss() -> tfs.TfsDataFrame:
    return tfs.TfsDataFrame(
        pd.DataFrame(
            {
                "betx": [101.0, 102.0, 103.0],
                "bety": [201.0, 202.0, 203.0],
                "alfx": [11.0, 12.0, 13.0],
                "alfy": [21.0, 22.0, 23.0],
                "dx": [10.0, 20.0, 30.0],
                "dy": [40.0, 50.0, 60.0],
                "dpx": [1.0, 2.0, 3.0],
                "dpy": [4.0, 5.0, 6.0],
            },
            index=["BPM1", "BPM2", "BPM3"],
        ),
        headers={"q1": 0.7, "q2": 0.8},
    )


def _build_zero_twiss() -> pd.DataFrame:
    """dp/p = 0 twiss with dispersion unlike the optics twiss at pt."""
    return pd.DataFrame(
        {
            "dx": [7.0, 8.0, 9.0],
            "dy": [4.5, 5.5, 6.5],
            "dpx": [0.7, 0.8, 0.9],
            "dpy": [0.45, 0.55, 0.65],
            "ddx": [70.0, 80.0, 90.0],
            "ddpx": [7.0, 8.0, 9.0],
            "ddy": [0.0, 0.0, 0.0],
            "ddpy": [0.0, 0.0, 0.0],
        },
        index=["BPM1", "BPM2", "BPM3"],
    )


def test_resolve_optics_uses_measured_phase_with_model_optics(tmp_path: Path) -> None:
    _build_measurement_folder(tmp_path)
    optics_tws = _build_model_twiss()

    # Force beta, alpha and dispersion from the model; phase (and tunes) stays measured.
    resolved = resolve_optics(
        optics_tws=optics_tws,
        zero_tws=_build_zero_twiss(),
        optics=OpticsInput(measurement_dir=tmp_path, sources={"phase": "measurement"}),
        bpm_names=["BPM1", "BPM2", "BPM3"],
    )
    tws = pd.DataFrame(resolved.tws)

    assert resolved.sources == {
        "phase": "measurement",
        "beta": "model",
        "alpha": "model",
        "dispersion": "model",
    }
    assert np.allclose(tws["mu1"].to_numpy(), [0.0, 0.2, 0.5])
    assert np.allclose(tws["mu2"].to_numpy(), [0.0, 0.15, 0.4])
    assert np.allclose(tws["betx"].to_numpy(), [101.0, 102.0, 103.0])
    assert np.allclose(tws["bety"].to_numpy(), [201.0, 202.0, 203.0])
    # Model dispersion is taken about pt = 0: from the zero twiss, not the optics twiss.
    assert np.allclose(tws["dx"].to_numpy(), [7.0, 8.0, 9.0])
    assert np.allclose(tws["dpx"].to_numpy(), [0.7, 0.8, 0.9])
    assert np.allclose(tws["ddx"].to_numpy(), [70.0, 80.0, 90.0])


def test_resolve_optics_keeps_measured_dispersion_with_model_beta_and_alpha(tmp_path: Path) -> None:
    _build_measurement_folder(tmp_path)
    optics_tws = _build_model_twiss()

    # Only beta and alpha from the model; phase and dispersion stay measured.
    resolved = resolve_optics(
        optics_tws=optics_tws,
        zero_tws=_build_zero_twiss(),
        optics=OpticsInput(
            measurement_dir=tmp_path,
            sources={"phase": "measurement", "dispersion": "measurement"},
        ),
        bpm_names=["BPM1", "BPM2", "BPM3"],
    )
    tws = pd.DataFrame(resolved.tws)

    assert resolved.sources["beta"] == "model"
    assert resolved.sources["alpha"] == "model"
    assert resolved.sources["dispersion"] == "measurement"
    assert np.allclose(tws["betx"].to_numpy(), [101.0, 102.0, 103.0])
    # Measured D and D' are used as measured (no shift to pt); D2 from the zero twiss.
    assert np.allclose(tws["dx"].to_numpy(), [1.0, 2.0, 3.0])
    assert np.allclose(tws["dpx"].to_numpy(), [0.1, 0.2, 0.3])
    assert np.allclose(tws["ddx"].to_numpy(), [70.0, 80.0, 90.0])


def test_resolve_optics_respects_reverse_phase_accumulation(tmp_path: Path) -> None:
    _build_measurement_folder(tmp_path)

    optics_tws = _build_model_twiss()
    resolved = resolve_optics(
        optics_tws=optics_tws,
        zero_tws=_build_zero_twiss(),
        optics=OpticsInput(
            measurement_dir=tmp_path,
            reverse_measurement_order=True,
            sources=dict.fromkeys(("phase", "beta", "alpha", "dispersion"), "measurement"),
        ),
        bpm_names=["BPM1", "BPM2", "BPM3"],
    )
    tws = pd.DataFrame(resolved.tws)

    assert resolved.sources == {
        "phase": "measurement",
        "beta": "measurement",
        "alpha": "measurement",
        "dispersion": "measurement",
    }
    assert list(tws.index) == ["BPM3", "BPM2", "BPM1"]
    assert np.allclose(tws["mu1"].to_numpy(), [0.0, 0.3, 0.5])
    assert np.allclose(tws["mu2"].to_numpy(), [0.0, 0.25, 0.4])


def _add_alpha_less_amplitude_files(measurement_dir: Path) -> None:
    """Rewrite the amplitude beta files the way omc3 really writes them.

    ``beta_amplitude_x/y.tfs`` carry no alpha column, so a beta-from-amplitude
    measurement can only get its alpha from ``beta_phase_x/y.tfs`` -- a
    different estimator, with a different beta attached to it. The phase betas
    here are deliberately unlike both the amplitude betas and the model.
    """
    names = ["BPM1", "BPM2", "BPM3"]
    s = [0.0, 10.0, 20.0]
    headers = {"Q1": 0.7, "Q2": 0.8}

    _write_measurement_file(
        measurement_dir / "beta_amplitude_x.tfs",
        {"NAME": names, "S": s, "BETX": [11.0, 12.0, 13.0], "ERRBETX": [0.1, 0.1, 0.1]},
        headers,
    )
    _write_measurement_file(
        measurement_dir / "beta_amplitude_y.tfs",
        {"NAME": names, "S": s, "BETY": [21.0, 22.0, 23.0], "ERRBETY": [0.1, 0.1, 0.1]},
        headers,
    )
    _write_measurement_file(
        measurement_dir / "beta_phase_x.tfs",
        {
            "NAME": names,
            "S": s,
            "BETX": [51.0, 52.0, 53.0],
            "ERRBETX": [0.5, 0.5, 0.5],
            "ALFX": [5.1, 5.2, 5.3],
            "ERRALFX": [0.5, 0.5, 0.5],
        },
        headers,
    )
    _write_measurement_file(
        measurement_dir / "beta_phase_y.tfs",
        {
            "NAME": names,
            "S": s,
            "BETY": [61.0, 62.0, 63.0],
            "ERRBETY": [0.5, 0.5, 0.5],
            "ALFY": [6.1, 6.2, 6.3],
            "ERRALFY": [0.5, 0.5, 0.5],
        },
        headers,
    )


def test_resolve_optics_pairs_measured_beta_with_model_alpha(tmp_path: Path) -> None:
    """``model_optics=["alpha"]`` keeps beta from amplitude and alpha from the model.

    Without the split, alpha would come from the beta-from-phase files (5.1-5.3
    here), which belong to a beta the reconstruction is not using.
    """
    _build_measurement_folder(tmp_path)
    _add_alpha_less_amplitude_files(tmp_path)
    optics_tws = _build_model_twiss()

    resolved = resolve_optics(
        optics_tws=optics_tws,
        zero_tws=_build_zero_twiss(),
        optics=OpticsInput(
            measurement_dir=tmp_path,
            sources={"phase": "measurement", "beta": "measurement", "dispersion": "measurement"},
        ),
        bpm_names=["BPM1", "BPM2", "BPM3"],
    )
    tws = pd.DataFrame(resolved.tws)

    assert resolved.sources["beta"] == "measurement"
    assert resolved.sources["alpha"] == "model"

    # Beta from beta_amplitude_x/y.tfs, not from beta_phase_x/y.tfs.
    assert np.allclose(tws["betx"].to_numpy(), [11.0, 12.0, 13.0])
    assert np.allclose(tws["bety"].to_numpy(), [21.0, 22.0, 23.0])

    # Alpha from the model, not the phase beta files.
    assert np.allclose(tws["alfx"].to_numpy(), [11.0, 12.0, 13.0])
    assert np.allclose(tws["alfy"].to_numpy(), [21.0, 22.0, 23.0])

    # Errors follow their own category: measured for beta, synthesised for alpha.
    assert np.allclose(tws["sqrt_betax_err"].to_numpy(), 0.1 / (2.0 * np.sqrt([11.0, 12.0, 13.0])))
    assert np.allclose(tws["alfax_err"].to_numpy(), 0.01)


def _beam2_twiss(name: str, seq_dir: int) -> pd.DataFrame:
    """Twiss at the BPMs of one of the two sequences of the same beam-2 optics."""
    accelerator = LHC(beam=2, sequence_file=SEQUENCES / name, energy=6800, seq_dir=seq_dir)
    interface = AcceleratorMadInterface(accelerator)
    interface.observe()
    return interface.run_twiss(coupling=True, chrom=True)


def _write_measurement(measurement_dir: Path, twiss: pd.DataFrame) -> None:
    """Write ``twiss`` as an OMC3 measurement folder."""
    names = list(twiss.index)
    s = twiss["s"].to_numpy()
    headers = {"Q1": twiss.headers["q1"] % 1, "Q2": twiss.headers["q2"] % 1}
    for plane, mode, mu in (("x", "11", "mu1"), ("y", "22", "mu2")):
        upper = plane.upper()
        advance = (np.roll(twiss[mu].to_numpy(), -1) - twiss[mu].to_numpy()) % 1
        tables = {
            "beta_amplitude": {f"BET{upper}": f"beta{mode}", f"ALF{upper}": f"alfa{mode}"},
            "orbit": {upper: plane},
            "dispersion": {f"D{upper}": f"d{plane}", f"DP{upper}": f"dp{plane}"},
        }
        for stem, columns in tables.items():
            data = {"NAME": names, "S": s}
            data |= {column: twiss[source].to_numpy() for column, source in columns.items()}
            _write_measurement_file(measurement_dir / f"{stem}_{plane}.tfs", data, headers)
        phase = {"NAME": names, "NAME2": names[1:] + names[:1], f"PHASE{upper}": advance}
        phase[f"ERRPHASE{upper}"] = np.full(len(names), 1e-3)
        _write_measurement_file(measurement_dir / f"phase_{plane}.tfs", phase, headers)


def test_reversed_measurement_matches_the_twiss_of_the_reversed_beam(tmp_path: Path) -> None:
    """Reversing a beam-4 measurement must give the optics of the beam-2 sequence."""
    beam2 = _beam2_twiss("lhcb2_b2_crossing.seq", -1)
    beam4 = _beam2_twiss("lhcb2_b4_crossing.seq", 1)
    _write_measurement(tmp_path, beam4)
    reverse, _ = build_twiss_from_measurements(tmp_path, reverse_bpm_order=True)
    assert sorted(reverse.index) == sorted(beam2.index)
    beam2 = beam2.loc[reverse.index]
    columns = {"BETX": "beta11", "BETY": "beta22", "ALFX": "alfa11", "ALFY": "alfa22"}
    columns |= {"X": "x", "Y": "y", "DX": "dx", "DPX": "dpx", "DY": "dy", "DPY": "dpy"}
    for column, source in columns.items():
        expected = beam2[source].to_numpy()
        scale = np.abs(expected).max()
        assert scale > 0, column
        np.testing.assert_allclose(
            reverse[column], expected, rtol=0, atol=RTOL_TWISS * scale, err_msg=column
        )
