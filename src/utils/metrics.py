"""Evaluation metrics and regime-stratified summaries for FluxoSP Step 3."""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np
import pandas as pd


def _to_1d_float(values: Iterable[float] | np.ndarray) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim != 1:
        arr = arr.ravel()
    return arr


def wape(y_true: Iterable[float] | np.ndarray, y_pred: Iterable[float] | np.ndarray) -> float:
    """Weighted Absolute Percentage Error: sum(|y - y_hat|) / sum(|y|).

    Returns NaN when the input is empty or sum(|y_true|) == 0.
    """
    yt = _to_1d_float(y_true)
    yp = _to_1d_float(y_pred)
    if yt.size == 0:
        return float("nan")
    denom = float(np.sum(np.abs(yt)))
    if denom == 0.0:
        return float("nan")
    return float(np.sum(np.abs(yt - yp)) / denom)


def mae(y_true: Iterable[float] | np.ndarray, y_pred: Iterable[float] | np.ndarray) -> float:
    """Mean Absolute Error (in meters)."""
    yt = _to_1d_float(y_true)
    yp = _to_1d_float(y_pred)
    if yt.size == 0:
        return float("nan")
    return float(np.mean(np.abs(yt - yp)))


def rmse(y_true: Iterable[float] | np.ndarray, y_pred: Iterable[float] | np.ndarray) -> float:
    """Root Mean Squared Error (in meters)."""
    yt = _to_1d_float(y_true)
    yp = _to_1d_float(y_pred)
    if yt.size == 0:
        return float("nan")
    return float(np.sqrt(np.mean((yt - yp) ** 2)))


def pinball_loss(
    y_true: Iterable[float] | np.ndarray,
    y_pred: Iterable[float] | np.ndarray,
    alpha: float,
) -> float:
    """Quantile (pinball) loss for quantile level alpha in (0, 1)."""
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must be strictly between 0 and 1, got {alpha}")
    yt = _to_1d_float(y_true)
    yp = _to_1d_float(y_pred)
    if yt.size == 0:
        return float("nan")
    diff = yt - yp
    return float(np.mean(np.maximum(alpha * diff, (alpha - 1.0) * diff)))


def empirical_coverage(
    y_true: Iterable[float] | np.ndarray,
    y_low: Iterable[float] | np.ndarray,
    y_high: Iterable[float] | np.ndarray,
) -> float:
    """Fraction of y_true falling inside [y_low, y_high] (inclusive)."""
    yt = _to_1d_float(y_true)
    yl = _to_1d_float(y_low)
    yh = _to_1d_float(y_high)
    if yt.size == 0:
        return float("nan")
    return float(np.mean((yt >= yl) & (yt <= yh)))


def mean_interval_width(
    y_low: Iterable[float] | np.ndarray,
    y_high: Iterable[float] | np.ndarray,
) -> float:
    """Mean width (y_high - y_low) in meters."""
    yl = _to_1d_float(y_low)
    yh = _to_1d_float(y_high)
    if yl.size == 0:
        return float("nan")
    return float(np.mean(yh - yl))


def recall_at_top_k(
    slot_ids: Iterable | np.ndarray,
    y_true: Iterable[float] | np.ndarray,
    y_pred: Iterable[float] | np.ndarray,
    k: int = 10,
    corridor_ids: Iterable | np.ndarray | None = None,
    min_positive_corridors: int | None = None,
) -> dict[str, float | int]:
    """Compute mean per-slot Recall@Top-K critical corridors.

    To avoid arbitrary tie-breaking across all-zero overnight slots (e.g. 03:00 AM),
    evaluation restricts by default to active slots where at least `min_positive_corridors`
    (default `k`) corridors have strictly positive true congestion (`y_true > 0`).

    Ties are broken deterministically by ascending corridor_id (when provided) or
    original positional order.
    """
    if k <= 0:
        raise ValueError(f"k must be positive, got {k}")
    min_pos = k if min_positive_corridors is None else min_positive_corridors

    slots = np.asarray(slot_ids)
    yt = _to_1d_float(y_true)
    yp = _to_1d_float(y_pred)
    n = yt.size
    if n == 0:
        return {"recall_at_k": float("nan"), "n_eval_slots": 0, "n_total_slots": 0}

    if corridor_ids is None:
        tie_key = np.arange(n, dtype=np.int64)
    else:
        cids = np.asarray(corridor_ids)
        _, tie_key = np.unique(cids, return_inverse=True)

    # Sort once by (slot_id, tie_key) so each slot forms a contiguous block
    # with deterministic corridor ordering.
    order = np.lexsort((tie_key, slots))
    slots_s = slots[order]
    yt_s = yt[order]
    yp_s = yp[order]

    # Fast vectorized path when every slot has the exact same corridor count (panel grid)
    _, start_idx, counts = np.unique(slots_s, return_index=True, return_counts=True)
    n_total_slots = int(start_idx.size)

    if n_total_slots > 0 and np.all(counts == counts[0]):
        n_c = int(counts[0])
        if n_c < k:
            return {
                "recall_at_k": float("nan"),
                "n_eval_slots": 0,
                "n_total_slots": n_total_slots,
            }
        yt_mat = yt_s.reshape(n_total_slots, n_c)
        yp_mat = yp_s.reshape(n_total_slots, n_c)
        active_mask = np.sum(yt_mat > 0.0, axis=1) >= min_pos
        n_eval = int(np.sum(active_mask))
        if n_eval == 0:
            return {
                "recall_at_k": float("nan"),
                "n_eval_slots": 0,
                "n_total_slots": n_total_slots,
            }
        yt_act = yt_mat[active_mask]
        yp_act = yp_mat[active_mask]
        # Negate values and use mergesort (stable) so earlier tie_key wins ties
        top_true = np.argsort(-yt_act, axis=1, kind="mergesort")[:, :k]
        top_pred = np.argsort(-yp_act, axis=1, kind="mergesort")[:, :k]
        # Vectorized intersection count via boolean membership
        matches = np.any(top_pred[:, :, None] == top_true[:, None, :], axis=2)
        recalls = np.sum(matches, axis=1) / float(k)
        return {
            "recall_at_k": float(np.mean(recalls)),
            "n_eval_slots": n_eval,
            "n_total_slots": n_total_slots,
        }

    # General ragged path (variable corridors per slot)
    recalls_list: list[float] = []
    for s_idx, cnt in zip(start_idx, counts):
        if cnt < k:
            continue
        yt_blk = yt_s[s_idx : s_idx + cnt]
        if int(np.sum(yt_blk > 0.0)) < min_pos:
            continue
        yp_blk = yp_s[s_idx : s_idx + cnt]
        top_true = set(np.argsort(-yt_blk, kind="mergesort")[:k].tolist())
        top_pred = set(np.argsort(-yp_blk, kind="mergesort")[:k].tolist())
        recalls_list.append(len(top_true & top_pred) / float(k))

    if not recalls_list:
        return {
            "recall_at_k": float("nan"),
            "n_eval_slots": 0,
            "n_total_slots": n_total_slots,
        }
    return {
        "recall_at_k": float(np.mean(recalls_list)),
        "n_eval_slots": len(recalls_list),
        "n_total_slots": n_total_slots,
    }


def _regime_masks(df: pd.DataFrame) -> dict[str, np.ndarray]:
    hour = df["hour"].to_numpy()
    heavy = df["is_heavy_rain"].to_numpy().astype(bool)
    am_peak = (hour >= 7) & (hour <= 9)
    pm_peak = (hour >= 17) & (hour <= 19)
    off_peak = ~(am_peak | pm_peak)
    return {
        "overall": np.ones(len(df), dtype=bool),
        "am_peak": am_peak,
        "pm_peak": pm_peak,
        "off_peak": off_peak,
        "dry": ~heavy,
        "heavy_rain": heavy,
    }


def evaluate_point_regimes(
    df: pd.DataFrame,
    y_true_col: str,
    y_pred_col: str,
    connected_corridors: set[str] | None = None,
    k: int = 10,
) -> pd.DataFrame:
    """Compute point metrics stratified by outage filter, corridor scope, and regime."""
    rows: list[dict[str, object]] = []
    outage_arr = df["meta_is_cet_outage_day"].to_numpy().astype(bool)
    corridors_str = df["corridor_id"].astype(str).to_numpy()

    outage_slices: list[tuple[str, np.ndarray]] = [
        ("all_days", np.ones(len(df), dtype=bool)),
        ("no_outage", ~outage_arr),
    ]

    scopes: list[tuple[str, np.ndarray]] = [
        ("all_60", np.ones(len(df), dtype=bool)),
    ]
    if connected_corridors is not None:
        conn_mask = np.isin(corridors_str, list(connected_corridors))
        scopes.append(("connected_59", conn_mask))

    base_regimes = _regime_masks(df)
    slots_all = df["slot_30min"].to_numpy()
    yt_all = df[y_true_col].to_numpy(dtype=np.float64)
    yp_all = df[y_pred_col].to_numpy(dtype=np.float64)

    for outage_name, outage_mask in outage_slices:
        for scope_name, scope_mask in scopes:
            base_mask = outage_mask & scope_mask
            for regime_name, regime_mask in base_regimes.items():
                mask = base_mask & regime_mask
                n_rows = int(np.sum(mask))
                if n_rows == 0:
                    continue
                yt = yt_all[mask]
                yp = yp_all[mask]
                rec = recall_at_top_k(
                    slots_all[mask],
                    yt,
                    yp,
                    k=k,
                    corridor_ids=corridors_str[mask],
                )
                rows.append(
                    {
                        "outage_filter": outage_name,
                        "corridor_scope": scope_name,
                        "regime": regime_name,
                        "n_rows": n_rows,
                        "mean_y_true": float(np.mean(yt)),
                        "wape": wape(yt, yp),
                        "mae": mae(yt, yp),
                        "rmse": rmse(yt, yp),
                        "recall_at_10": rec["recall_at_k"],
                        "n_eval_slots": rec["n_eval_slots"],
                    }
                )
    return pd.DataFrame(rows)


def evaluate_interval_regimes(
    df: pd.DataFrame,
    y_true_col: str,
    y_low_col: str,
    y_high_col: str,
    q05_col: str | None = None,
    q50_col: str | None = None,
    q95_col: str | None = None,
) -> pd.DataFrame:
    """Compute interval coverage, width, Pinball Loss, and active/peak coverage by regime."""
    rows: list[dict[str, object]] = []
    outage_arr = df["meta_is_cet_outage_day"].to_numpy().astype(bool)
    outage_slices = [
        ("all_days", np.ones(len(df), dtype=bool)),
        ("no_outage", ~outage_arr),
    ]
    base_regimes = _regime_masks(df)
    target_regimes = ["overall", "dry", "heavy_rain", "am_peak", "pm_peak"]

    yt_all = df[y_true_col].to_numpy(dtype=np.float64)
    yl_all = df[y_low_col].to_numpy(dtype=np.float64)
    yh_all = df[y_high_col].to_numpy(dtype=np.float64)
    q05_all = df[q05_col].to_numpy(dtype=np.float64) if q05_col else None
    q50_all = df[q50_col].to_numpy(dtype=np.float64) if q50_col else None
    q95_all = df[q95_col].to_numpy(dtype=np.float64) if q95_col else None

    for outage_name, outage_mask in outage_slices:
        for regime_name in target_regimes:
            mask = outage_mask & base_regimes[regime_name]
            n_rows = int(np.sum(mask))
            if n_rows == 0:
                continue
            yt = yt_all[mask]
            yl = yl_all[mask]
            yh = yh_all[mask]

            active_mask = yt > 0.0
            n_active = int(np.sum(active_mask))
            if n_active > 0:
                active_cov = empirical_coverage(yt[active_mask], yl[active_mask], yh[active_mask])
                active_width = mean_interval_width(yl[active_mask], yh[active_mask])
                peak_thresh = float(np.quantile(yt[active_mask], 0.90))
                peak_mask = yt >= peak_thresh
                n_peak = int(np.sum(peak_mask))
                peak_cov = empirical_coverage(yt[peak_mask], yl[peak_mask], yh[peak_mask])
                peak_width = mean_interval_width(yl[peak_mask], yh[peak_mask])
            else:
                active_cov = float("nan")
                active_width = float("nan")
                peak_thresh = float("nan")
                n_peak = 0
                peak_cov = float("nan")
                peak_width = float("nan")

            row: dict[str, object] = {
                "outage_filter": outage_name,
                "regime": regime_name,
                "n_rows": n_rows,
                "mean_y_true": float(np.mean(yt)),
                "empirical_coverage": empirical_coverage(yt, yl, yh),
                "mean_interval_width": mean_interval_width(yl, yh),
                "n_active_rows": n_active,
                "active_coverage": active_cov,
                "active_mean_width": active_width,
                "peak_p90_threshold": peak_thresh,
                "n_peak_rows": n_peak,
                "peak_coverage": peak_cov,
                "peak_mean_width": peak_width,
            }
            if q05_all is not None:
                row["pinball_q05"] = pinball_loss(yt, q05_all[mask], 0.05)
            if q50_all is not None:
                row["pinball_q50"] = pinball_loss(yt, q50_all[mask], 0.50)
            if q95_all is not None:
                row["pinball_q95"] = pinball_loss(yt, q95_all[mask], 0.95)
            rows.append(row)

    return pd.DataFrame(rows)
