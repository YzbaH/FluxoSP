"""Baseline 1 — Strictly Causal Rolling Historical Seasonality."""

from __future__ import annotations

import numpy as np
import polars as pl


def compute_rolling_seasonality(
    panel_pl: pl.DataFrame,
    horizon_minutes: int,
    window_weeks: int = 8,
) -> np.ndarray:
    """Compute strictly causal trailing rolling historical seasonality for `t + horizon`.

    For each row `(corridor_id, t)` targeting `t_target = t + horizon_minutes`,
    predicts the mean of actual congestion at the SAME `(corridor_id, dow_target, slot_of_day_target)`
    over the preceding `1 .. window_weeks` weeks:
        `t_target - 7d, t_target - 14d, ..., t_target - 7*window_weeks d`.

    Since `horizon_minutes <= 60`, every historical observation used in the average
    occurs at least `6 days 23 hours` strictly BEFORE forecast origin `t`, guaranteeing
    zero temporal leakage.
    """
    if horizon_minutes <= 0 or horizon_minutes % 30 != 0:
        raise ValueError(f"horizon_minutes must be a positive multiple of 30, got {horizon_minutes}")
    if window_weeks <= 0:
        raise ValueError(f"window_weeks must be positive, got {window_weeks}")

    base = panel_pl.select(
        [
            pl.arange(0, pl.len(), eager=False).alias("_row_idx"),
            pl.col("corridor_id").cast(pl.Utf8).alias("corridor_id"),
            pl.col("slot_30min"),
            pl.col("congestion_t0").cast(pl.Float32),
        ]
    )

    # Build lookup table of strictly causal rolling mean keyed by (corridor_id, target_slot)
    lookup = (
        base.select(["corridor_id", "slot_30min", "congestion_t0"])
        .with_columns(
            [
                pl.col("slot_30min").dt.weekday().alias("_dow"),
                (
                    pl.col("slot_30min").dt.hour().cast(pl.Int16) * 2
                    + (pl.col("slot_30min").dt.minute().cast(pl.Int16) // 30)
                ).alias("_slot_of_day"),
            ]
        )
        .sort(["corridor_id", "_dow", "_slot_of_day", "slot_30min"])
        .with_columns(
            pl.col("congestion_t0")
            .shift(1)
            .rolling_mean(window_size=window_weeks, min_samples=1)
            .over(["corridor_id", "_dow", "_slot_of_day"])
            .alias("seasonal_pred")
        )
        .select(
            [
                pl.col("corridor_id"),
                pl.col("slot_30min").alias("_target_slot"),
                pl.col("seasonal_pred").cast(pl.Float32),
            ]
        )
    )

    # Join each origin row's target timestamp `t + horizon` to its strictly past rolling mean
    joined = (
        base.with_columns(
            (pl.col("slot_30min") + pl.duration(minutes=horizon_minutes)).alias("_target_slot")
        )
        .join(lookup, on=["corridor_id", "_target_slot"], how="left")
        .sort("_row_idx")
    )

    preds = (
        joined["seasonal_pred"]
        .fill_null(0.0)
        .clip(lower_bound=0.0)
        .to_numpy()
        .astype(np.float32)
    )
    return preds
