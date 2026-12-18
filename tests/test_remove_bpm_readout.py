"""BPM readout inversion: (x, y)_read = diag(1 + g) R(theta) (x, y), R = [[c, s], [-s, c]]."""

import numpy as np
import pandas as pd

from tmom_recon.reconstruction import remove_bpm_readout

THETA = 0.02
GAINS = {("x", "BPM1"): 0.03, ("y", "BPM1"): -0.02, ("x", "BPM2"): -0.01, ("y", "BPM2"): 0.04}
ROLLS = {"BPM1": THETA, "BPM2": -0.5 * THETA}


def _truth() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    return pd.DataFrame(
        {
            "name": ["bpm1", "bpm2"] * 3,
            "x": rng.normal(size=6),
            "y": rng.normal(size=6),
            "var_x": rng.uniform(1, 2, size=6),
            "var_y": rng.uniform(1, 2, size=6),
        }
    )


def _read(truth: pd.DataFrame) -> pd.DataFrame:
    read = truth.copy()
    upper = truth["name"].str.upper()
    theta = upper.map(ROLLS).to_numpy()
    c, s = np.cos(theta), np.sin(theta)
    x, y = c * truth["x"] + s * truth["y"], -s * truth["x"] + c * truth["y"]
    read["x"] = x * (1 + upper.map(lambda n: GAINS["x", n]).to_numpy())
    read["y"] = y * (1 + upper.map(lambda n: GAINS["y", n]).to_numpy())
    return read


def test_roll_sign_convention() -> None:
    """A beam on x reads -sin(theta) on y for a positive roll."""
    read = pd.DataFrame({"name": ["BPM1"], "x": [np.cos(THETA)], "y": [-np.sin(THETA)]})
    corrected = remove_bpm_readout(read, {}, ROLLS)
    np.testing.assert_allclose(corrected[["x", "y"]].to_numpy(), [[1.0, 0.0]], atol=1e-15)


def test_gains_and_rolls_are_inverted() -> None:
    truth = _truth()
    corrected = remove_bpm_readout(_read(truth), GAINS, ROLLS)
    np.testing.assert_allclose(corrected[["x", "y"]], truth[["x", "y"]], atol=1e-14)


def test_no_rolls_is_the_gain_only_inverse() -> None:
    read = _truth()
    out = remove_bpm_readout(read, GAINS)
    factor = 1 + read["name"].str.upper().map(lambda n: GAINS["x", n]).to_numpy()
    np.testing.assert_allclose(out["x"], read["x"] / factor, atol=1e-15)
    np.testing.assert_allclose(out["var_x"], read["var_x"] / factor**2, atol=1e-15)


def test_variances_rotate() -> None:
    read = _truth()
    out = remove_bpm_readout(read, {}, ROLLS)
    theta = read["name"].str.upper().map(ROLLS).to_numpy()
    c2, s2 = np.cos(theta) ** 2, np.sin(theta) ** 2
    np.testing.assert_allclose(out["var_x"], c2 * read["var_x"] + s2 * read["var_y"], atol=1e-15)
    np.testing.assert_allclose(out["var_y"], s2 * read["var_x"] + c2 * read["var_y"], atol=1e-15)
