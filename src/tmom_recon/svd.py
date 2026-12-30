from __future__ import annotations

import logging

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def _gd_optimal_threshold(singular_values: np.ndarray, rows: int, cols: int) -> int:
    """Return the Gavish-Donoho hard-threshold rank estimate.

    Args:
        singular_values: Singular values in descending order.
        rows: Number of matrix rows.
        cols: Number of matrix columns.

    Returns:
        Estimated rank, clipped to at least one mode.

    Note:
        This uses the common polynomial approximation for the universal
        singular value threshold from Gavish and Donoho (2014):
        ``tau = median(s) * (0.56*beta**3 - 0.95*beta**2 + 1.82*beta + 1.43)``,
        where ``beta`` is the matrix aspect ratio in ``(0, 1]``.
    """
    beta = rows / cols if rows <= cols else cols / rows
    coefficient = 0.56 * beta**3 - 0.95 * beta**2 + 1.82 * beta + 1.43
    threshold = np.median(singular_values) * coefficient
    chosen_rank = int(np.sum(singular_values > threshold))
    logger.debug("GD optimal threshold retained %d modes", max(chosen_rank, 1))
    return max(chosen_rank, 1)


def _fill_small_nans(matrix: np.ndarray, max_gap: int = 5) -> np.ndarray:
    """Interpolate short NaN gaps along each BPM column.

    Args:
        matrix: Input matrix with turns on rows and BPMs on columns.
        max_gap: Largest contiguous NaN span to interpolate. Longer spans are
            left as missing values.

    Returns:
        Matrix with short gaps interpolated and long gaps preserved.
    """
    matrix_frame = pd.DataFrame(matrix)
    filled_frame = matrix_frame.copy()
    for column in matrix_frame.columns:
        series = matrix_frame[column]
        na_mask = series.isna().to_numpy()
        filled_series = series.interpolate(limit_direction="both")
        if na_mask.any():
            long_gaps: list[tuple[int, int]] = []
            gap_start: int | None = None
            for index, is_missing in enumerate(na_mask):
                if is_missing and gap_start is None:
                    gap_start = index
                at_gap_end = (not is_missing) or index == len(na_mask) - 1
                if at_gap_end and gap_start is not None:
                    gap_stop = index if is_missing else index - 1
                    if (gap_stop - gap_start + 1) > max_gap:
                        long_gaps.append((gap_start, gap_stop))
                    gap_start = None
            for gap_start, gap_stop in long_gaps:
                filled_series.iloc[gap_start : gap_stop + 1] = np.nan
        filled_frame[column] = filled_series
    logger.debug("Interpolated short NaN gaps in %d BPM columns", len(matrix_frame.columns))
    return filled_frame.to_numpy(dtype=float)


def _pivot_to_matrix(
    meas_df: pd.DataFrame, component: str, turn_range: np.ndarray, bpm_list: list[str]
) -> np.ndarray:
    """Pivot one long-format component into a turn-by-BPM matrix.

    Args:
        meas_df: Long-format measurement table.
        component: Column name to pivot.
        turn_range: Consecutive turn range for reindexing.
        bpm_list: BPM ordering for the matrix columns.

    Returns:
        Pivoted matrix.
    """
    rows, cols = _matrix_cells(meas_df, turn_range, bpm_list)
    return _fill_matrix(meas_df, component, rows, cols, (len(turn_range), len(bpm_list)))


def _matrix_cells(
    meas_df: pd.DataFrame, turn_range: np.ndarray, bpm_list: list[str]
) -> tuple[np.ndarray, np.ndarray]:
    """Matrix row and column of every table row; -1 outside ``turn_range`` or ``bpm_list``."""
    rows = meas_df["turn"].to_numpy(dtype=np.int64) - int(turn_range[0])
    rows[(rows < 0) | (rows >= len(turn_range))] = -1
    codes, names = pd.factorize(meas_df["name"])
    cols = pd.Index(bpm_list).get_indexer(names)[codes]
    inside = (rows >= 0) & (cols >= 0)
    filled = np.zeros((len(turn_range), len(bpm_list)), dtype=bool)
    filled[rows[inside], cols[inside]] = True
    if filled.sum() != inside.sum():
        raise ValueError("Measurement table has duplicate (turn, name) rows")
    return rows, cols


def _fill_matrix(
    meas_df: pd.DataFrame,
    component: str,
    rows: np.ndarray,
    cols: np.ndarray,
    shape: tuple[int, int],
) -> np.ndarray:
    matrix = np.full(shape, np.nan)
    inside = (rows >= 0) & (cols >= 0)
    matrix[rows[inside], cols[inside]] = meas_df[component].to_numpy(dtype=float)[inside]
    return matrix


def _compute_centre(
    matrix: np.ndarray, centre: str | None, weights: np.ndarray | None = None
) -> np.ndarray | float:
    """Compute the centring offset for an SVD cleaning pass.

    Args:
        matrix: Matrix to centre.
        centre: One of ``"bpm"``, ``"global"``, or ``None``.
        weights: Optional non-negative weights with the same shape as
            ``matrix``.

    Returns:
        Per-column means, a scalar global mean, or ``0.0`` when no centring is
        requested.
    """
    if centre is None:
        return 0.0
    if weights is None:
        finite = np.isfinite(matrix)
        if centre == "bpm":
            numerator = np.nansum(matrix, axis=0, keepdims=True)
            denominator = np.sum(finite, axis=0, keepdims=True)
            return np.divide(
                numerator,
                denominator,
                out=np.zeros_like(numerator),
                where=denominator > 0,
            )
        if centre == "global":
            numerator = np.array([[np.nansum(matrix)]], dtype=float)
            denominator = np.array([[np.sum(finite)]], dtype=float)
            return np.divide(
                numerator,
                denominator,
                out=np.zeros_like(numerator),
                where=denominator > 0,
            )
        return 0.0

    safe_weights = np.where(np.isfinite(matrix), weights, 0.0)
    weighted_values = np.where(np.isfinite(matrix), matrix * safe_weights, 0.0)
    if centre == "bpm":
        numerator = np.sum(weighted_values, axis=0, keepdims=True)
        denominator = np.sum(safe_weights, axis=0, keepdims=True)
    elif centre == "global":
        numerator = np.array([[np.sum(weighted_values)]], dtype=float)
        denominator = np.array([[np.sum(safe_weights)]], dtype=float)
    else:
        return 0.0
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.divide(
            numerator, denominator, out=np.zeros_like(numerator), where=denominator > 0
        )


def _plane_centres(
    matrix: np.ndarray, centre: str | None, weights: np.ndarray | None, n_planes: int
) -> np.ndarray:
    """:func:`_compute_centre` of each of ``n_planes`` equal column blocks, as one row."""
    blocks = np.split(np.arange(matrix.shape[1]), n_planes)
    return np.concatenate(
        [
            np.broadcast_to(
                _compute_centre(matrix[:, b], centre, None if weights is None else weights[:, b]),
                (1, len(b)),
            )
            for b in blocks
        ],
        axis=1,
    )


def _select_rank(
    shape: tuple[int, ...],
    singular_values: np.ndarray,
    rank: int | str,
) -> int:
    """Resolve the requested SVD rank.

    Args:
        shape: Shape of the decomposed matrix.
        singular_values: Singular values from the decomposition.
        rank: Integer rank or ``"auto"``.

    Returns:
        Chosen rank.
    """
    rows, cols = shape
    logger.debug(
        "SVD completed for %dx%d matrix with %d singular values", rows, cols, len(singular_values)
    )
    chosen_rank = (
        _gd_optimal_threshold(singular_values, rows, cols) if rank == "auto" else int(rank)
    )
    logger.debug("Chosen rank: %d", chosen_rank)
    return chosen_rank


def _truncated_svd(
    matrix: np.ndarray,
    rank: int | str,
) -> tuple[np.ndarray, int, np.ndarray]:
    """Reconstruct a matrix from its leading singular modes.

    Args:
        matrix: Input matrix to decompose.
        rank: Integer rank or ``"auto"``.

    Returns:
        Reconstructed matrix, chosen rank and full singular value spectrum.
    """
    u_matrix, singular_values, vt_matrix = np.linalg.svd(matrix, full_matrices=False)
    chosen_rank = _select_rank(matrix.shape, singular_values, rank)
    reconstructed = (
        u_matrix[:, :chosen_rank]
        @ np.diag(singular_values[:chosen_rank])
        @ vt_matrix[:chosen_rank, :]
    )
    return reconstructed, chosen_rank, singular_values


def _prepare_column_scales(
    variance_matrix: np.ndarray,
    observed_mask: np.ndarray,
    component: str,
) -> np.ndarray:
    """Validate variances and derive one standard deviation per device column.

    Args:
        variance_matrix: Variance matrix aligned with the measurement matrix.
        observed_mask: Boolean mask for entries with observed measurements.
        component: Name of the cleaned plane for error messages.

    Returns:
        Row vector of per-device standard deviations.

    Raises:
        ValueError: If an observed entry lacks a finite positive variance.
    """
    invalid_mask = observed_mask & (~np.isfinite(variance_matrix) | (variance_matrix <= 0.0))
    if np.any(invalid_mask):
        n_invalid_bpms = int(np.any(invalid_mask, axis=0).sum())
        logger.warning(
            "Ignoring %d BPM(s) with non-finite or non-positive %s variances in weighted SVD",
            n_invalid_bpms,
            component,
        )
        observed_mask = observed_mask & ~invalid_mask

    column_scales = np.full((1, variance_matrix.shape[1]), np.nan, dtype=float)
    for column_index in range(variance_matrix.shape[1]):
        column_variances = variance_matrix[:, column_index][observed_mask[:, column_index]]
        if column_variances.size > 0:
            column_scales[0, column_index] = np.sqrt(float(np.median(column_variances)))
    return column_scales


def _svd_clean_matrix(
    matrix: np.ndarray,
    *,
    centre: str | None,
    rank: int | str,
    max_nan_gap: int,
    variance_matrix: np.ndarray | None = None,
    variance_name: str = "measurement",
    fix_zero_columns: bool = False,
    n_planes: int = 1,
) -> tuple[np.ndarray, int, np.ndarray]:
    """Clean a turn-by-device matrix with truncated SVD.

    Args:
        matrix: Turn-by-device measurement matrix: ``n_planes`` equal column
            blocks (e.g. ``[x | y]`` BPM columns), decomposed together.
        centre: One of ``"bpm"``, ``"global"`` (one offset per plane block), or
            ``None``.
        rank: Integer rank or ``"auto"``.
        max_nan_gap: Largest measurement gap to interpolate before
            decomposition.
        fix_zero_columns: Whether exact zeros are valid measurements. By
            default, any BPM column containing an exact zero is treated as a
            dead-reading column and returned as NaN. Set this to ``True`` when
            zeros are legitimate samples.
        variance_matrix: Optional variance matrix. When provided, the cleaner
            derives one standard deviation per device column, whitens each
            column before applying SVD, and rescales afterwards.
        variance_name: Plane name used in validation messages.
        n_planes: Number of equal column blocks, centred separately.

    Returns:
        Cleaned matrix, chosen rank and full singular value spectrum.
    """
    if not fix_zero_columns:
        # Exact zeros are an OP dead-reading workaround signalling a faulty BPM, not
        # real measurements. Match harpy: drop the whole BPM (column) if any of its
        # turns is exactly zero, so it propagates out as NaN for harpy to flag too.
        matrix = matrix.copy()
        matrix[:, np.any(matrix == 0.0, axis=0)] = np.nan
    missing_mask = np.isnan(matrix)
    filled_matrix = _fill_small_nans(matrix, max_gap=max_nan_gap)

    if variance_matrix is None:
        centre_offset = _plane_centres(filled_matrix, centre, None, n_planes)
        centred_matrix = np.nan_to_num(filled_matrix - centre_offset, copy=False)
        reconstructed, chosen_rank, singular_values = _truncated_svd(centred_matrix, rank)
        cleaned_matrix = reconstructed + centre_offset
    else:
        column_scales = _prepare_column_scales(
            variance_matrix, ~missing_mask, component=variance_name
        )
        invalid_columns = np.isnan(column_scales[0])
        if np.any(invalid_columns):
            missing_mask[:, invalid_columns] = True
            filled_matrix[:, invalid_columns] = np.nan
        weights = np.broadcast_to(1.0 / (column_scales**2), filled_matrix.shape)
        centre_offset = _plane_centres(filled_matrix, centre, weights, n_planes)
        centred_matrix = filled_matrix - centre_offset
        scaled_matrix = np.nan_to_num(centred_matrix / column_scales, copy=False)
        reconstructed, chosen_rank, singular_values = _truncated_svd(scaled_matrix, rank)
        cleaned_matrix = reconstructed * column_scales + centre_offset

    cleaned_matrix[missing_mask] = np.nan
    return cleaned_matrix, chosen_rank, singular_values


def _clean_planes(
    meas_df: pd.DataFrame,
    bpm_list: list[str] | None,
    *,
    center: str | None,
    rank: int | str,
    max_nan_gap: int,
    fix_zero_columns: bool,
    weighted: bool,
) -> pd.DataFrame:
    """Clean ``x`` and ``y`` with one SVD of the turn-by-BPM matrix ``[x | y]``.

    A coupled mode moves both planes on the same turn pattern, so the joint
    decomposition keeps a drive's cross-plane line in the same mode as its
    own-plane line; per-plane cleaning at the same rank would drop it. ``rank``
    counts joint modes (two per betatron mode: two drives or two free modes
    need 4).
    """
    if weighted:
        missing_columns = {"x", "y", "turn", "var_x", "var_y"}.difference(meas_df.columns)
        if missing_columns:
            missing = ", ".join(sorted(missing_columns))
            raise ValueError(f"Weighted SVD cleaning requires columns: {missing}")
    if bpm_list is None:
        bpm_list = meas_df["name"].unique().tolist()

    turn_range = np.arange(int(meas_df["turn"].min()), int(meas_df["turn"].max()) + 1)
    logger.debug("Processing %d BPMs over %d turns", len(bpm_list), len(turn_range))
    rows, cols = _matrix_cells(meas_df, turn_range, bpm_list)
    shape = (len(turn_range), len(bpm_list))
    matrix = np.hstack([_fill_matrix(meas_df, p, rows, cols, shape) for p in "xy"])
    variance = (
        np.hstack([_fill_matrix(meas_df, f"var_{p}", rows, cols, shape) for p in "xy"])
        if weighted
        else None
    )
    cleaned, chosen_rank, singular_values = _svd_clean_matrix(
        matrix,
        centre=center,
        rank=rank,
        max_nan_gap=max_nan_gap,
        variance_matrix=variance,
        variance_name="measurement",
        fix_zero_columns=fix_zero_columns,
        n_planes=2,
    )
    n_bpms = len(bpm_list)
    result = meas_df[["turn", "name", *meas_df.columns.drop(["turn", "name"])]].reset_index(
        drop=True
    )
    inside = (rows >= 0) & (cols >= 0)
    for i, plane in enumerate("xy"):
        values = np.full(len(result), np.nan)
        values[inside] = cleaned[rows[inside], i * n_bpms + cols[inside]]
        result[plane] = values
    result.attrs["svd_rank"] = chosen_rank
    result.attrs["svd_singular_values"] = tuple(float(v) for v in singular_values)
    result.attrs["centre"] = center
    result.attrs["center"] = center
    result.attrs["svd_weighted"] = weighted
    return result


def svd_clean_measurements(
    meas_df: pd.DataFrame,
    bpm_list: list[str] | None = None,
    center: str | None = "bpm",
    rank: int | str = "auto",
    max_nan_gap: int = 5,
    fix_zero_columns: bool = False,
) -> pd.DataFrame:
    """Clean BPM measurements with one truncated SVD of ``[x | y]``.

    Args:
        meas_df: Long-format measurement table containing at least ``turn``,
            ``name``, ``x``, and ``y`` columns.
        bpm_list: Optional BPM ordering. When omitted, the order from
            ``meas_df`` is used.
        center: Centring mode: ``"bpm"``, ``"global"`` (per plane), or ``None``.
        rank: Integer joint rank or ``"auto"`` (Gavish-Donoho threshold).
        max_nan_gap: Largest contiguous missing span to interpolate before
            decomposition.
        fix_zero_columns: Whether exact zeros are valid measurements. By
            default, any BPM column containing an exact zero is treated as a
            dead-reading column and returned as NaN.

    Returns:
        Copy of the input measurements with cleaned ``x`` and ``y`` values.
    """
    logger.info("Starting SVD cleaning of measurements")
    return _clean_planes(
        meas_df,
        bpm_list,
        center=center,
        rank=rank,
        max_nan_gap=max_nan_gap,
        fix_zero_columns=fix_zero_columns,
        weighted=False,
    )


def weighted_svd_clean_measurements(
    meas_df: pd.DataFrame,
    bpm_list: list[str] | None = None,
    center: str | None = "bpm",
    rank: int | str = "auto",
    max_nan_gap: int = 5,
    fix_zero_columns: bool = False,
) -> pd.DataFrame:
    """Clean BPM measurements with one variance-weighted truncated SVD of ``[x | y]``.

    Each BPM column is whitened by its own ``var_x``/``var_y`` before the joint
    decomposition and rescaled afterwards.

    Args:
        meas_df: Long-format measurement table containing at least ``turn``,
            ``name``, ``x``, ``y``, ``var_x``, and ``var_y`` columns.
        bpm_list: Optional BPM ordering. When omitted, the order from
            ``meas_df`` is used.
        center: Centring mode: ``"bpm"``, ``"global"`` (per plane), or ``None``.
        rank: Integer joint rank or ``"auto"`` (Gavish-Donoho threshold).
        max_nan_gap: Largest contiguous missing span to interpolate before
            decomposition.
        fix_zero_columns: Whether exact zeros are valid measurements. By
            default, any BPM column containing an exact zero is treated as a
            dead-reading column and returned as NaN.

    Returns:
        Copy of the input measurements with cleaned ``x`` and ``y`` values.

    Raises:
        ValueError: If ``var_x`` or ``var_y`` are missing, or if observed
            measurements do not have finite positive variances.
    """
    logger.info("Starting weighted SVD cleaning of measurements")
    return _clean_planes(
        meas_df,
        bpm_list,
        center=center,
        rank=rank,
        max_nan_gap=max_nan_gap,
        fix_zero_columns=fix_zero_columns,
        weighted=True,
    )
