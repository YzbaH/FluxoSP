"""Schema loading, leakage guardrails, and strict chronological splits for FluxoSP."""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import polars as pl

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PANEL_PATH = PROJECT_ROOT / "data" / "processed" / "fluxosp_training_panel.parquet"
SCHEMA_PATH = PROJECT_ROOT / "data" / "processed" / "fluxosp_training_schema.json"
ADJACENCY_PATH = PROJECT_ROOT / "data" / "processed" / "corridor_adjacency.parquet"


@dataclass(frozen=True)
class SplitSpec:
    """Inclusive chronological window [start, end] for a dataset split."""

    name: str
    start: datetime
    end: datetime


# Primary Clean Holdout (Fold 2 — Test 2023)
# Strict chronological chain: Train_fit < Val_es < Calib_CQR < Test_2023
PRIMARY_SPLITS: dict[str, SplitSpec] = {
    "train_fit": SplitSpec(
        name="train_fit",
        start=datetime(2019, 1, 1, 0, 0, 0),
        end=datetime(2022, 3, 31, 23, 30, 0),
    ),
    "val_es": SplitSpec(
        name="val_es",
        start=datetime(2022, 4, 1, 0, 0, 0),
        end=datetime(2022, 6, 30, 23, 30, 0),
    ),
    "calib_cqr": SplitSpec(
        name="calib_cqr",
        start=datetime(2022, 7, 1, 0, 0, 0),
        end=datetime(2022, 12, 31, 23, 30, 0),
    ),
    "test": SplitSpec(
        name="test",
        start=datetime(2023, 1, 1, 0, 0, 0),
        end=datetime(2023, 12, 31, 23, 30, 0),
    ),
}

# Auxiliary Rolling-Origin Fold (Fold 1 — 2022 Holdout across COVID -> Post-COVID)
FOLD1_SPLITS: dict[str, SplitSpec] = {
    "train_fit": SplitSpec(
        name="train_fit",
        start=datetime(2019, 1, 1, 0, 0, 0),
        end=datetime(2021, 9, 30, 23, 30, 0),
    ),
    "val_es": SplitSpec(
        name="val_es",
        start=datetime(2021, 10, 1, 0, 0, 0),
        end=datetime(2021, 12, 31, 23, 30, 0),
    ),
    "test": SplitSpec(
        name="test",
        start=datetime(2022, 1, 1, 0, 0, 0),
        end=datetime(2022, 12, 31, 23, 30, 0),
    ),
}


def load_schema(schema_path: Path | str = SCHEMA_PATH) -> dict[str, Any]:
    """Load the official Step 2 training panel schema JSON."""
    with Path(schema_path).open("r", encoding="utf-8") as f:
        return json.load(f)


def assert_no_leakage(feature_cols: list[str], schema: dict[str, Any]) -> None:
    """Assert no metadata, target, or key columns are present in feature_cols."""
    forbidden = (
        set(schema.get("METADATA_COLS", []))
        | set(schema.get("TARGET_COLS", []))
        | set(schema.get("KEY_COLS", []))
        | {"meta_is_cet_outage_day"}
    )
    leaked = sorted(set(feature_cols) & forbidden)
    if leaked:
        raise ValueError(f"Leakage detected! Forbidden columns in X: {leaked}")


def get_feature_sets(schema: dict[str, Any]) -> dict[str, list[str]]:
    """Return strictly validated feature sets derived from fluxosp_training_schema.json.

    Note on H2 design:
    - `local` retains citywide macro features (`city_congestion_t0`, `city_congestion_lag_30m`)
      while excluding the 4 corridor-to-corridor `graph` features. This isolates directed
      corridor topology cleanly from citywide macro congestion level.
    """
    all_schema = list(schema["FEATURE_COLS"])
    graph_only = list(schema["feature_groups"]["graph"])
    graph_set = set(graph_only)
    local = [c for c in all_schema if c not in graph_set]

    assert_no_leakage(all_schema, schema)
    assert_no_leakage(local, schema)
    assert_no_leakage(graph_only, schema)

    return {
        "all_schema": all_schema,
        "local": local,
        "graph_only": graph_only,
    }


def load_connected_corridors(adjacency_path: Path | str = ADJACENCY_PATH) -> set[str]:
    """Return the set of corridor_ids with at least one edge in corridor_adjacency.parquet."""
    adj = pl.read_parquet(adjacency_path, columns=["src_corridor_id", "dst_corridor_id"])
    src = set(adj["src_corridor_id"].cast(pl.Utf8).to_list())
    dst = set(adj["dst_corridor_id"].cast(pl.Utf8).to_list())
    return src | dst


def verify_split_ordering(splits: dict[str, SplitSpec], order: list[str]) -> None:
    """Verify splits are strictly chronological and non-overlapping."""
    prev_end: datetime | None = None
    prev_name: str | None = None
    for name in order:
        spec = splits[name]
        if spec.start > spec.end:
            raise ValueError(f"Split {name} has start > end: {spec}")
        if prev_end is not None and spec.start <= prev_end:
            raise ValueError(
                f"Split {name} starts at {spec.start} <= previous {prev_name} end {prev_end}"
            )
        prev_end = spec.end
        prev_name = name


def make_chronological_mask(
    slot_30min: pd.Series | pl.Series | np.ndarray,
    spec: SplitSpec,
    horizon_minutes: int,
    target_values: np.ndarray | None = None,
) -> np.ndarray:
    """Return boolean mask enforcing zero boundary leakage across split edges.

    Requires BOTH:
      1. `slot_30min >= spec.start`
      2. `slot_30min + horizon_minutes <= spec.end`
    so the supervised target at `t + horizon` NEVER peeks into the following split.
    """
    if horizon_minutes <= 0:
        raise ValueError(f"horizon_minutes must be positive, got {horizon_minutes}")

    ts = pd.to_datetime(slot_30min)
    ts_np = ts.to_numpy(dtype="datetime64[us]")
    start_np = np.datetime64(spec.start, "us")
    max_origin = spec.end - timedelta(minutes=horizon_minutes)
    max_origin_np = np.datetime64(max_origin, "us")

    mask = (ts_np >= start_np) & (ts_np <= max_origin_np)
    if target_values is not None:
        t_arr = np.asarray(target_values, dtype=np.float64)
        mask = mask & np.isfinite(t_arr)
    return mask
