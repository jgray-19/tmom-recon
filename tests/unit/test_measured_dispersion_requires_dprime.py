"""Measured dispersion must arrive complete; resolve_optics never derives D'."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest
import tfs

from tmom_recon.optics import OpticsInput, resolve_optics

if TYPE_CHECKING:
    from pathlib import Path

NAMES = [f"BPM{index}" for index in range(8)]


def _model() -> tfs.TfsDataFrame:
    phase = np.linspace(0.0, 1.0, len(NAMES), endpoint=False)
    frame = tfs.TfsDataFrame(
        {
            "s": np.arange(len(NAMES), dtype=float),
            "betx": 10.0 + phase,
            "bety": 8.0 - phase,
            "alfx": phase,
            "alfy": -phase,
            "mu1": 4.17 * phase,
            "mu2": 4.23 * phase,
            "dx": 1.0 + phase,
            "dy": 0.1 * phase,
            "dpx": 0.05 * phase,
            "dpy": 0.02 * phase,
        },
        index=NAMES,
    )
    frame.headers = {"q1": 4.17, "q2": 4.23}
    return frame


def _expected() -> tfs.TfsDataFrame:
    tws = _model()
    tws["dx"] += 0.3
    tws["dy"] += 0.05
    return tws


def _write(path: Path, columns: dict) -> None:
    tfs.write(path, tfs.TfsDataFrame(columns, index=NAMES[: len(columns["S"])]), save_index="NAME")


def _write_measurement(directory: Path, *, with_dprime: bool) -> None:
    tws = _expected()
    s = tws["s"].to_numpy()
    for plane, mu in (("x", "mu1"), ("y", "mu2")):
        up = plane.upper()
        _write(
            directory / f"beta_amplitude_{plane}.tfs",
            {"S": s, f"BET{up}": tws[f"bet{plane}"], f"ALF{up}": tws[f"alf{plane}"]},
        )
        _write(directory / f"orbit_{plane}.tfs", {"S": s, up: np.zeros(len(s))})
        _write(
            directory / f"phase_{plane}.tfs",
            {
                "S": s[:-1],
                "NAME2": NAMES[1:],
                f"PHASE{up}": np.diff(tws[mu]),
                f"ERRPHASE{up}": np.full(len(s) - 1, 1e-3),
            },
        )
        dispersion = {"S": s, f"D{up}": tws[f"d{plane}"], f"ERRD{up}": np.full(len(s), 1e-3)}
        if with_dprime:
            dispersion[f"DP{up}"] = tws[f"dp{plane}"]
            dispersion[f"ERRDP{up}"] = np.full(len(s), 1e-4)
        _write(directory / f"dispersion_{plane}.tfs", dispersion)


def _resolve(directory: Path):
    return resolve_optics(
        optics_tws=_model(),
        zero_tws=_model(),
        optics=OpticsInput(measurement_dir=directory, sources={"dispersion": "measurement"}),
    )


def test_measured_dispersion_without_dprime_is_rejected(tmp_path) -> None:
    _write_measurement(tmp_path, with_dprime=False)
    with pytest.raises(KeyError, match="dpx"):
        _resolve(tmp_path)


def test_supplied_dprime_is_used_verbatim(tmp_path) -> None:
    _write_measurement(tmp_path, with_dprime=True)
    resolved = _resolve(tmp_path)
    expected = _expected()
    for column in ("dx", "dy", "dpx", "dpy"):
        np.testing.assert_allclose(resolved.tws[column], expected[column])
