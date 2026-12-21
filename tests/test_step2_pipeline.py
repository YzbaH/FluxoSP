"""Adversarial verification and leakage audit for the FluxoSP Step 2 pipeline.

Run with:
    /home/absy/Projects/FluxoSP/.venv/bin/python -m unittest discover -s tests -v
"""

from __future__ import annotations

import ast
import json
import sys
import unittest
from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pyogrio

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.features import build_dataset  # noqa: E402
from src.ingestion.geosampa import filter_active_corridors  # noqa: E402

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
EXTERNAL_GEOSAMPA_DIR = PROJECT_ROOT / "data" / "external" / "geosampa"
RAW_CGESP_DIR = PROJECT_ROOT / "data" / "raw" / "cgesp"

PANEL_PATH = PROCESSED_DIR / "fluxosp_training_panel.parquet"
SCHEMA_PATH = PROCESSED_DIR / "fluxosp_training_schema.json"
CET_SUMMARY_PATH = PROCESSED_DIR / "cet_corridors_summary.parquet"
CET_PANEL_PATH = PROCESSED_DIR / "cet_lentidao_trechos_sp.parquet"
CGESP_PATH = PROCESSED_DIR / "cgesp_alagamentos_sp.parquet"
CORRIDOR_MAPPING_PATH = PROCESSED_DIR / "corridor_mapping.parquet"
CORRIDOR_ADJ_PATH = PROCESSED_DIR / "corridor_adjacency.parquet"
INFOSIGA_PATH = PROCESSED_DIR / "infosiga_sinistros_sp.parquet"
INMET_PATH = PROCESSED_DIR / "inmet_sp_capital.parquet"

CLASSIF_VIARIA_PATH = EXTERNAL_GEOSAMPA_DIR / "classificacao_viaria_cet.geojson"
CORREDORES_ONIBUS_PATH = EXTERNAL_GEOSAMPA_DIR / "corredores_onibus.geojson"

PIPELINE_SOURCE_FILES = [
    PROJECT_ROOT / "src" / "ingestion" / "cet.py",
    PROJECT_ROOT / "src" / "ingestion" / "cgesp.py",
    PROJECT_ROOT / "src" / "features" / "corridor_graph.py",
    PROJECT_ROOT / "src" / "features" / "build_dataset.py",
]

FORBIDDEN_SUBSTRINGS = (
    "pontos_alagamento",
    "risco_ocorrencia_alagamento",
    "deploy/box/",
    "rclone",
)


def _iter_non_docstring_code_strings(tree: ast.AST) -> list[tuple[int, str]]:
    """Collect string constants and names from AST excluding module/class/func docstrings."""
    docstring_nodes: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            if (
                node.body
                and isinstance(node.body[0], ast.Expr)
                and isinstance(node.body[0].value, ast.Constant)
                and isinstance(node.body[0].value.value, str)
            ):
                docstring_nodes.add(id(node.body[0].value))

    found: list[tuple[int, str]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            if id(node) not in docstring_nodes:
                found.append((getattr(node, "lineno", -1), node.value))
        elif isinstance(node, ast.Name):
            found.append((getattr(node, "lineno", -1), node.id))
        elif isinstance(node, ast.Attribute):
            found.append((getattr(node, "lineno", -1), node.attr))
    return found


def _normalize_cge_text(text: str) -> str:
    """Normalize text for independent CGE-SP phrase matching checks."""
    return build_dataset._normalize_text(text)


class TestStep2Pipeline(unittest.TestCase):
    """Independent adversarial audit of the FluxoSP Step 2 data pipeline."""

    panel: pd.DataFrame
    schema_meta: dict[str, Any]
    corridor_mapping: pd.DataFrame
    corridor_adj: pd.DataFrame

    @classmethod
    def setUpClass(cls) -> None:
        cls.schema_meta = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
        cls.corridor_mapping = pd.read_parquet(CORRIDOR_MAPPING_PATH)
        cls.corridor_adj = pd.read_parquet(CORRIDOR_ADJ_PATH)
        # Load panel columns needed across structural & causality checks once.
        needed_cols = [
            "corridor_id",
            "slot_30min",
            "target_t30",
            "target_t60",
            "congestion_t0",
            "congestion_lag_30m",
            "congestion_diff_30m",
            "nbr_congestion_wmean_t0",
            "nbr_congestion_wmean_lag_30m",
            "opp_dir_congestion_t0",
            "city_congestion_lag_30m",
            "infosiga_victim_1h",
            "infosiga_notificacao_1h",
            "infosiga_city_victim_1h",
            "infosiga_city_notificacao_1h",
            "rain_1h",
            "rain_3h",
            "rain_6h",
            "rain_1h_city_max",
            "rain_3h_city_max",
            "rain_6h_city_max",
            "is_heavy_rain",
            "cge_city_active_total",
            "cge_city_active_intransitavel",
            "cge_city_max_elapsed_min",
            "cge_corridor_active_count",
        ]
        cls.panel = pd.read_parquet(PANEL_PATH, columns=needed_cols)

    # ------------------------------------------------------------------
    # 1. Static Anti-Leakage & Code Hygiene
    # ------------------------------------------------------------------
    def test_no_2026_flood_leakage_or_forbidden_refs(self) -> None:
        for path in PIPELINE_SOURCE_FILES:
            source = path.read_text(encoding="utf-8")
            tree = ast.parse(source, filename=str(path))
            tokens = _iter_non_docstring_code_strings(tree)
            for lineno, value in tokens:
                for forbidden in FORBIDDEN_SUBSTRINGS:
                    self.assertNotIn(
                        forbidden,
                        value,
                        msg=f"Forbidden ref '{forbidden}' in executable AST of {path}:{lineno}: {value!r}",
                    )

        # Ensure corridor_graph.py explicitly calls filter_active_corridors
        cg_source = (PROJECT_ROOT / "src" / "features" / "corridor_graph.py").read_text(encoding="utf-8")
        cg_tree = ast.parse(cg_source, filename="corridor_graph.py")
        call_names = set()
        for node in ast.walk(cg_tree):
            if isinstance(node, ast.Call):
                if isinstance(node.func, ast.Name):
                    call_names.add(node.func.id)
                elif isinstance(node.func, ast.Attribute):
                    call_names.add(node.func.attr)
        self.assertIn(
            "filter_active_corridors",
            call_names,
            "corridor_graph.py must call filter_active_corridors for bus corridors",
        )

        # Schema contract verification against build_dataset.py exports and Parquet columns
        parquet_cols = pq.ParquetFile(PANEL_PATH).schema_arrow.names
        groups = {
            "KEY_COLS": list(build_dataset.KEY_COLS),
            "TARGET_COLS": list(build_dataset.TARGET_COLS),
            "METADATA_COLS": list(build_dataset.METADATA_COLS),
            "FEATURE_COLS": list(build_dataset.FEATURE_COLS),
        }
        for key, exported in groups.items():
            self.assertEqual(
                self.schema_meta[key],
                exported,
                f"fluxosp_training_schema.json[{key!r}] does not match build_dataset.{key}",
            )

        self.assertIn("meta_is_cet_outage_day", groups["METADATA_COLS"])
        self.assertNotIn("meta_is_cet_outage_day", groups["FEATURE_COLS"])

        # Pairwise disjointness
        seen: set[str] = set()
        for key, cols in groups.items():
            self.assertEqual(len(cols), len(set(cols)), f"Duplicate column inside {key}")
            overlap = seen.intersection(cols)
            self.assertFalse(overlap, f"Columns in multiple schema groups ({key}): {overlap}")
            seen.update(cols)

        self.assertEqual(
            seen,
            set(parquet_cols),
            "Union of schema groups must equal exact columns of fluxosp_training_panel.parquet",
        )
        self.assertEqual(len(parquet_cols), 69)

    # ------------------------------------------------------------------
    # 2. GeoSampa Refresh
    # ------------------------------------------------------------------
    def test_geosampa_layers(self) -> None:
        self.assertTrue(CLASSIF_VIARIA_PATH.exists(), f"Missing {CLASSIF_VIARIA_PATH}")
        info = pyogrio.read_info(CLASSIF_VIARIA_PATH)
        self.assertGreaterEqual(info["features"], 200_000)
        self.assertEqual(str(info["crs"]), "EPSG:4326")

        self.assertTrue(CORREDORES_ONIBUS_PATH.exists(), f"Missing {CORREDORES_ONIBUS_PATH}")
        bus_gdf = gpd.read_file(CORREDORES_ONIBUS_PATH)
        active_bus = filter_active_corridors(bus_gdf)
        self.assertEqual(len(active_bus), 40)
        self.assertTrue((active_bus["dc_tipo_status_corredor_onibus"] == "Em Operação").all())

    # ------------------------------------------------------------------
    # 3. CET Ingestion & Pre-2023 Ranking Purity
    # ------------------------------------------------------------------
    def test_cet_panel_and_pre2023_ranking(self) -> None:
        summary = pd.read_parquet(CET_SUMMARY_PATH)
        expected_top60 = set(
            summary.sort_values("total_extensao_2019_2022_m", ascending=False)
            .head(60)["corridor_id"]
            .tolist()
        )
        actual_top60 = set(summary.loc[summary["is_selected_top_n"], "corridor_id"].tolist())
        self.assertEqual(len(actual_top60), 60)
        self.assertEqual(
            actual_top60,
            expected_top60,
            "Selected Top-60 corridors do not match strict pre-2023 ranking",
        )

        cet = pd.read_parquet(CET_PANEL_PATH)
        self.assertEqual(cet.shape, (5_258_880, 5))
        self.assertEqual(cet["corridor_id"].nunique(), 60)
        self.assertEqual(cet["slot_30min"].nunique(), 87_648)
        self.assertEqual(int(cet.isna().sum().sum()), 0)
        for num_col in ("extensao_m", "extensao_expressa_m", "n_trechos_ativos"):
            self.assertTrue((cet[num_col] >= 0).all(), f"Negative values found in {num_col}")

        # Verify strictly sorted by (corridor_id, slot_30min) and 0 duplicates
        cid_codes = cet["corridor_id"].astype(str).to_numpy()
        slots_ns = cet["slot_30min"].to_numpy()
        # Check non-decreasing lexicographically and strictly increasing slot within same corridor
        same_cid = cid_codes[1:] == cid_codes[:-1]
        self.assertTrue(
            np.all((cid_codes[1:] > cid_codes[:-1]) | (same_cid & (slots_ns[1:] > slots_ns[:-1]))),
            "cet_lentidao_trechos_sp.parquet is not strictly sorted / unique on (corridor_id, slot_30min)",
        )

    # ------------------------------------------------------------------
    # 4. CGE-SP Historical Scrape
    # ------------------------------------------------------------------
    def test_cgesp_completeness_and_timestamps(self) -> None:
        html_files = sorted(RAW_CGESP_DIR.rglob("*.html"))
        self.assertEqual(len(html_files), 1_826)
        expected_dates = pd.date_range("2019-01-01", "2023-12-31", freq="D").strftime("%Y-%m-%d").tolist()
        actual_dates = sorted(p.stem for p in html_files)
        self.assertEqual(actual_dates, expected_dates)

        cge = pd.read_parquet(CGESP_PATH)
        self.assertEqual(cge.shape, (4_310, 14))
        self.assertEqual(int(cge["ts_inicio"].isna().sum()), 0)
        self.assertEqual(int(cge["ts_fim"].isna().sum()), 0)
        self.assertTrue((cge["ts_fim"] >= cge["ts_inicio"]).all())

        imputed = cge.loc[cge["ts_fim_imputed"]]
        self.assertGreater(len(imputed), 0)
        max_imputed_dur = (imputed["ts_fim"] - imputed["ts_inicio"]).max()
        self.assertLessEqual(
            max_imputed_dur,
            pd.Timedelta(hours=6),
            f"Imputed CGE-SP duration exceeded 6h: {max_imputed_dur}",
        )

    # ------------------------------------------------------------------
    # 5. Corridor Mapping & Directed Adjacency Graph
    # ------------------------------------------------------------------
    def test_corridor_mapping_and_graph(self) -> None:
        cm = self.corridor_mapping
        self.assertEqual(len(cm), 60)
        self.assertFalse(cm["match_source"].isna().any())
        self.assertFalse((cm["match_source"].astype(str).str.strip() == "").any())
        self.assertTrue(cm["centroid_lat"].between(-24.05, -23.30).all())
        self.assertTrue(cm["centroid_lon"].between(-46.90, -46.30).all())
        self.assertTrue(set(cm["nearest_inmet_station"].unique()).issubset({"A701", "A771"}))
        self.assertTrue(pd.api.types.is_bool_dtype(cm["has_active_bus_corridor"]))

        expressways = cm[cm["corredor"].str.upper().str.contains("MARGINAL TIET|MARGINAL PINHEIR", regex=True)]
        self.assertGreater(len(expressways), 0)
        self.assertFalse(
            expressways["has_active_bus_corridor"].any(),
            "Expressways (Marginal Tietê / Pinheiros) must have has_active_bus_corridor == False",
        )

        adj = self.corridor_adj
        self.assertTrue((adj["src_corridor_id"] != adj["dst_corridor_id"]).all(), "Self-loops detected in adjacency!")
        self.assertEqual(
            int(adj.duplicated(subset=["src_corridor_id", "dst_corridor_id", "edge_type"]).sum()),
            0,
            "Duplicate edges found on (src_corridor_id, dst_corridor_id, edge_type)",
        )
        weight_sums = adj.groupby(["dst_corridor_id", "edge_type"])["weight_norm"].sum()
        np.testing.assert_allclose(weight_sums.to_numpy(), np.ones(len(weight_sums)), atol=1e-5)

    # ------------------------------------------------------------------
    # 6. Training Panel Structure, Targets, Lags & Corridor-Boundary Isolation
    # ------------------------------------------------------------------
    def test_training_panel_structure_and_lags(self) -> None:
        pf = pq.ParquetFile(PANEL_PATH)
        self.assertEqual((pf.metadata.num_rows, len(pf.schema_arrow.names)), (5_258_880, 69))

        p = self.panel
        cid_codes = p["corridor_id"].astype(str).to_numpy()
        slots_ns = p["slot_30min"].to_numpy()
        same_cid = cid_codes[1:] == cid_codes[:-1]
        self.assertTrue(
            np.all((cid_codes[1:] > cid_codes[:-1]) | (same_cid & (slots_ns[1:] > slots_ns[:-1]))),
            "Panel is not strictly sorted / unique on (corridor_id, slot_30min)",
        )

        # Start boundary isolation: no cross-corridor shift bleed at 2019-01-01 00:00:00
        t_start = p.loc[p["slot_30min"] == pd.Timestamp("2019-01-01 00:00:00")]
        self.assertEqual(len(t_start), 60)
        for col in (
            "congestion_lag_30m",
            "congestion_diff_30m",
            "nbr_congestion_wmean_lag_30m",
            "city_congestion_lag_30m",
        ):
            self.assertTrue(t_start[col].isna().all(), f"Expected all NaN at t_start for {col}")

        # End boundary isolation: exact NaN counts for target_t30 and target_t60
        t_end = p.loc[p["slot_30min"] == pd.Timestamp("2023-12-31 23:30:00")]
        self.assertEqual(len(t_end), 60)
        self.assertTrue(t_end["target_t30"].isna().all())
        self.assertTrue(t_end["target_t60"].isna().all())
        self.assertEqual(int(p["target_t30"].isna().sum()), 60)
        self.assertEqual(int(p["target_t60"].isna().sum()), 120)

        # Spot-check exact target alignment across 5 corridors on non-zero rush-hour slots
        sample_cids = sorted(p["corridor_id"].astype(str).unique())[:5]
        for cid in sample_cids:
            sub = p.loc[
                (p["corridor_id"] == cid) & (p["congestion_t0"] > 0) & (p["slot_30min"].dt.hour.isin([8, 18]))
            ]
            row = sub.iloc[len(sub) // 2]
            t = row["slot_30min"]
            lookup = p.loc[
                (p["corridor_id"] == cid)
                & (p["slot_30min"].isin([t + pd.Timedelta(minutes=30), t + pd.Timedelta(minutes=60)])),
                ["slot_30min", "congestion_t0"],
            ].set_index("slot_30min")["congestion_t0"]
            np.testing.assert_allclose(row["target_t30"], lookup[t + pd.Timedelta(minutes=30)], atol=1e-5)
            np.testing.assert_allclose(row["target_t60"], lookup[t + pd.Timedelta(minutes=60)], atol=1e-5)

        # Independently recompute graph neighbor & opposite-dir features on 10 rush-hour timestamps
        sample_ts = [
            pd.Timestamp("2019-03-14 08:30:00"),
            pd.Timestamp("2019-06-18 18:00:00"),
            pd.Timestamp("2019-10-22 18:30:00"),
            pd.Timestamp("2020-02-10 09:00:00"),
            pd.Timestamp("2021-05-11 18:00:00"),
            pd.Timestamp("2022-03-15 08:30:00"),
            pd.Timestamp("2022-08-23 18:30:00"),
            pd.Timestamp("2023-03-16 09:00:00"),
            pd.Timestamp("2023-07-12 18:00:00"),
            pd.Timestamp("2023-11-09 18:30:00"),
        ]
        all_needed_ts = sorted(set(sample_ts) | {t - pd.Timedelta(minutes=30) for t in sample_ts})
        sub_p = p.loc[
            p["slot_30min"].isin(all_needed_ts),
            [
                "corridor_id",
                "slot_30min",
                "congestion_t0",
                "nbr_congestion_wmean_t0",
                "nbr_congestion_wmean_lag_30m",
                "opp_dir_congestion_t0",
            ],
        ].copy()
        sub_p["corridor_id"] = sub_p["corridor_id"].astype(str)

        adj = self.corridor_adj
        spatial_edges = adj.loc[adj["edge_type"] == "spatial_transfer"]
        opp_edges = adj.loc[adj["edge_type"] == "same_corridor_opposite_dir"]
        self.assertGreater(len(spatial_edges), 0)
        self.assertGreater(len(opp_edges), 0)

        for t in sample_ts:
            cur = sub_p.loc[sub_p["slot_30min"] == t].set_index("corridor_id")
            prev = sub_p.loc[sub_p["slot_30min"] == (t - pd.Timedelta(minutes=30))].set_index("corridor_id")

            # Opposite direction check
            for row in opp_edges.itertuples(index=False):
                expected_opp = float(cur.loc[row.src_corridor_id, "congestion_t0"])
                actual_opp = float(cur.loc[row.dst_corridor_id, "opp_dir_congestion_t0"])
                np.testing.assert_allclose(actual_opp, expected_opp, atol=1e-3)

            # Weighted mean neighbor check (t0 and lag_30m) using spatial_transfer weight_norm
            for dst, grp in spatial_edges.groupby("dst_corridor_id"):
                exp_t0 = float(
                    np.sum(grp["weight_norm"].to_numpy() * cur.loc[grp["src_corridor_id"], "congestion_t0"].to_numpy())
                )
                exp_lag = float(
                    np.sum(grp["weight_norm"].to_numpy() * prev.loc[grp["src_corridor_id"], "congestion_t0"].to_numpy())
                )
                act_t0 = float(cur.loc[dst, "nbr_congestion_wmean_t0"])
                act_lag = float(cur.loc[dst, "nbr_congestion_wmean_lag_30m"])
                np.testing.assert_allclose(act_t0, exp_t0, atol=1e-3, err_msg=f"t={t} dst={dst} wmean_t0")
                np.testing.assert_allclose(act_lag, exp_lag, atol=1e-3, err_msg=f"t={t} dst={dst} wmean_lag")

    # ------------------------------------------------------------------
    # 7. Infosiga-SP Strict Causality & hora_ausente Exclusion
    # ------------------------------------------------------------------
    def test_infosiga_causality_and_hora_ausente(self) -> None:
        info = pd.read_parquet(
            INFOSIGA_PATH,
            columns=["data_sinistro_dt", "timestamp_sinistro", "hora_ausente", "is_notificacao"],
        )
        info_in_range = info.loc[
            (info["data_sinistro_dt"] >= pd.Timestamp("2019-01-01"))
            & (info["data_sinistro_dt"] <= pd.Timestamp("2023-12-31"))
        ].copy()
        info = info_in_range.loc[
            (info_in_range["timestamp_sinistro"] >= pd.Timestamp("2019-01-01"))
            & (info_in_range["timestamp_sinistro"] <= pd.Timestamp("2023-12-31 23:59:59"))
        ].copy()

        # Citywide panel series (same across all 60 corridors)
        city_p = self.panel.drop_duplicates(subset=["slot_30min"])[
            ["slot_30min", "infosiga_city_victim_1h", "infosiga_city_notificacao_1h"]
        ].set_index("slot_30min")

        valid = info.loc[(~info["hora_ausente"]) & info["timestamp_sinistro"].notna()].copy()
        valid["ts"] = valid["timestamp_sinistro"]

        # Helper to compute exact causal count in (t - 1h, t] (strictly <= t)
        # Note: build_dataset floors/ceils timestamps to 30min slots (ceil into next slot >= event ts).
        def exact_city_counts(ts_slot: pd.Timestamp) -> tuple[int, int]:
            lo = ts_slot - pd.Timedelta(minutes=60)
            hi = ts_slot
            w = valid.loc[(valid["ts"] > lo) & (valid["ts"] <= hi)]
            n_vic = int((~w["is_notificacao"]).sum())
            n_not = int(w["is_notificacao"].sum())
            return n_vic, n_not

        # 5 timestamps where crashes happened strictly inside :05..:25
        mid_slot = valid.loc[
            valid["ts"].dt.minute.between(5, 25) & (~valid["is_notificacao"])
        ].sort_values("ts")
        # Pick isolated hours where HH:00 has 0 new crashes from [HH:05, HH:25]
        picked_hours: list[pd.Timestamp] = []
        for ts in mid_slot["ts"].iloc[::500]:
            hh00 = ts.floor("h")
            if hh00 in picked_hours:
                continue
            # Ensure no crash right at hh00+30min boundary confusion
            if hh00 >= pd.Timestamp("2019-01-02") and hh00 <= pd.Timestamp("2023-12-30"):
                picked_hours.append(hh00)
            if len(picked_hours) == 5:
                break
        self.assertEqual(len(picked_hours), 5)

        for hh00 in picked_hours:
            hh30 = hh00 + pd.Timedelta(minutes=30)
            exp_v0, exp_n0 = exact_city_counts(hh00)
            exp_v30, exp_n30 = exact_city_counts(hh30)
            self.assertEqual(int(city_p.loc[hh00, "infosiga_city_victim_1h"]), exp_v0, f"Leak at {hh00}")
            self.assertEqual(int(city_p.loc[hh00, "infosiga_city_notificacao_1h"]), exp_n0, f"Leak at {hh00}")
            self.assertEqual(int(city_p.loc[hh30, "infosiga_city_victim_1h"]), exp_v30, f"Mismatch at {hh30}")
            self.assertEqual(int(city_p.loc[hh30, "infosiga_city_notificacao_1h"]), exp_n30, f"Mismatch at {hh30}")

        # Dates containing hora_ausente == True rows in 2019-2023 (using data_sinistro_dt since ts is NaT)
        missing_dates = sorted(
            info_in_range.loc[info_in_range["hora_ausente"], "data_sinistro_dt"].dropna().dt.floor("D").unique()
        )
        self.assertGreater(len(missing_dates), 0, "Expected hora_ausente==True rows in 2019-2023")
        for d in missing_dates[:5]:
            for h in (0, 6, 12, 18):
                t = pd.Timestamp(d) + pd.Timedelta(hours=h)
                exp_v, exp_n = exact_city_counts(t)
                self.assertEqual(
                    int(city_p.loc[t, "infosiga_city_victim_1h"]),
                    exp_v,
                    f"hora_ausente row leaked into infosiga_city_victim_1h at {t}",
                )
                self.assertEqual(
                    int(city_p.loc[t, "infosiga_city_notificacao_1h"]),
                    exp_n,
                    f"hora_ausente row leaked into infosiga_city_notificacao_1h at {t}",
                )

        # Verify victim and notificacao corridor-level features are both non-trivial and distinct
        v = self.panel["infosiga_victim_1h"]
        n = self.panel["infosiga_notificacao_1h"]
        self.assertGreater(float(v.sum()), 0.0)
        self.assertGreater(float(n.sum()), 0.0)
        self.assertFalse((v.to_numpy() == n.to_numpy()).all())

    # ------------------------------------------------------------------
    # 8. INMET Strict Causality & Warm-Up
    # ------------------------------------------------------------------
    def test_inmet_causality_and_warmup(self) -> None:
        p = self.panel
        warmup = p.loc[
            (p["slot_30min"] >= pd.Timestamp("2019-01-01 00:00:00"))
            & (p["slot_30min"] <= pd.Timestamp("2019-01-01 05:30:00"))
        ]
        self.assertEqual(len(warmup), 60 * 12)
        for col in (
            "rain_1h",
            "rain_3h",
            "rain_6h",
            "rain_1h_city_max",
            "rain_3h_city_max",
            "rain_6h_city_max",
        ):
            self.assertEqual(int(warmup[col].isna().sum()), 0, f"NaN in INMET warmup window for {col}")

        # Verify HH:30 uses HH:00 (strictly <= t) and NOT HH+1:00
        inmet = pd.read_parquet(INMET_PATH, columns=["timestamp_sp", "station_code", "precipitacao_mm"])
        inmet = inmet.loc[inmet["station_code"].isin(["A701", "A771"])].copy()
        city_rain = inmet.groupby("timestamp_sp")["precipitacao_mm"].max().sort_index()
        city_panel = p.drop_duplicates(subset=["slot_30min"]).set_index("slot_30min")["rain_1h_city_max"]

        diffs = city_rain.loc["2019-01-01":"2023-12-30"]
        picked: list[pd.Timestamp] = []
        for ts in diffs.index:
            nxt = ts + pd.Timedelta(hours=1)
            if nxt in diffs.index and pd.notna(diffs[ts]) and pd.notna(diffs[nxt]):
                if abs(float(diffs[ts]) - float(diffs[nxt])) >= 2.0:
                    picked.append(ts)
            if len(picked) == 5:
                break
        self.assertEqual(len(picked), 5)

        for hh00 in picked:
            hh30 = hh00 + pd.Timedelta(minutes=30)
            exp_val = float(diffs[hh00])
            future_val = float(diffs[hh00 + pd.Timedelta(hours=1)])
            act_val = float(city_panel.loc[hh30])
            np.testing.assert_allclose(act_val, exp_val, atol=1e-4, err_msg=f"INMET causality failed at {hh30}")
            self.assertGreater(abs(act_val - future_val), 1e-2, f"INMET leaked future hour at {hh30}")

        # Verify is_heavy_rain rule everywhere
        expected_heavy = ((p["rain_1h_city_max"] >= 5.0) | (p["rain_3h_city_max"] >= 10.0)).to_numpy()
        actual_heavy = p["is_heavy_rain"].to_numpy().astype(bool)
        np.testing.assert_array_equal(actual_heavy, expected_heavy)

    # ------------------------------------------------------------------
    # 9. CGE-SP Strict Causality & Phrase-Match Precision
    # ------------------------------------------------------------------
    def test_cgesp_causality_and_precision(self) -> None:
        cge = pd.read_parquet(CGESP_PATH)
        city_p = self.panel.drop_duplicates(subset=["slot_30min"]).set_index("slot_30min")

        # Include 2020-02-10 heavy flood, an overnight flood crossing midnight, and a mid-slot (:15) start
        overnight = cge.loc[cge["ts_inicio"].dt.date != cge["ts_fim"].dt.date]
        self.assertGreater(len(overnight), 0)
        ov_row = overnight.iloc[0]
        ov_ts = ov_row["ts_inicio"].ceil("30min")

        mid_slot = cge.loc[cge["ts_inicio"].dt.minute == 15]
        self.assertGreater(len(mid_slot), 0)
        ms_row = mid_slot.iloc[0]
        ms_before = ms_row["ts_inicio"].floor("30min")
        ms_after = ms_row["ts_inicio"].ceil("30min")

        check_ts = [
            pd.Timestamp("2020-02-10 08:00:00"),
            pd.Timestamp("2020-02-10 10:30:00"),
            ov_ts,
            ms_before,
            ms_after,
        ]
        for t in check_ts:
            active = cge.loc[(cge["ts_inicio"] <= t) & (t <= cge["ts_fim"])]
            expected_total = len(active)
            expected_intrans = int(active["is_intransitavel"].sum())
            expected_elapsed = (
                float(((t - active["ts_inicio"]).dt.total_seconds() / 60.0).max())
                if len(active) > 0
                else 0.0
            )
            self.assertEqual(int(city_p.loc[t, "cge_city_active_total"]), expected_total, f"Total mismatch at {t}")
            self.assertEqual(
                int(city_p.loc[t, "cge_city_active_intransitavel"]),
                expected_intrans,
                f"Intransitavel mismatch at {t}",
            )
            np.testing.assert_allclose(
                float(city_p.loc[t, "cge_city_max_elapsed_min"]),
                expected_elapsed,
                atol=1e-3,
                err_msg=f"Elapsed minutes mismatch at {t}",
            )

        # Verify AV. RIO BRANCO floods do NOT falsely trigger MARGINAL TIETÊ
        rio_branco = cge.loc[cge["via"].str.upper().str.contains("RIO BRANCO", na=False)]
        self.assertGreater(len(rio_branco), 0, "Expected AV. RIO BRANCO events in CGE-SP data")
        marginal_tiete_ids = self.corridor_mapping.loc[
            self.corridor_mapping["corredor"].str.upper().str.contains("MARGINAL TIET", na=False),
            "corridor_id",
        ].tolist()
        self.assertGreater(len(marginal_tiete_ids), 0)

        # Check the actual phrase-matching helper (_build_corridor_cge_phrases) for precision
        rb_row = rio_branco.iloc[0]
        rb_via_norm = _normalize_cge_text(str(rb_row["via"]))
        phrases_by_corridor = build_dataset._build_corridor_cge_phrases(self.corridor_mapping)
        for mt_id in marginal_tiete_ids:
            for phrase in phrases_by_corridor.get(mt_id, []):
                self.assertNotIn(
                    phrase,
                    rb_via_norm,
                    f"False-positive phrase {phrase!r} from {mt_id} matched {rb_via_norm!r}",
                )

        # Also check on panel slots where AV. RIO BRANCO was active and NO Marginal Tietê phrase matched any active via
        mt_all_phrases = sorted({ph for mt_id in marginal_tiete_ids for ph in phrases_by_corridor.get(mt_id, [])})
        only_rb_checked = 0
        for ev in rio_branco.itertuples(index=False):
            t_slot = ev.ts_inicio.ceil("30min")
            if t_slot > pd.Timestamp("2023-12-31 23:30:00"):
                continue
            active_now = cge.loc[(cge["ts_inicio"] <= t_slot) & (t_slot <= cge["ts_fim"])]
            if active_now["via"].apply(
                lambda v: any(ph in _normalize_cge_text(str(v)) for ph in mt_all_phrases)
            ).any():
                continue
            sub_mt = self.panel.loc[
                (self.panel["slot_30min"] == t_slot) & (self.panel["corridor_id"].isin(marginal_tiete_ids))
            ]
            self.assertEqual(
                int(sub_mt["cge_corridor_active_count"].sum()),
                0,
                f"AV. RIO BRANCO flood at {t_slot} falsely triggered Marginal Tietê",
            )
            only_rb_checked += 1
            if only_rb_checked >= 5:
                break
        self.assertGreater(only_rb_checked, 0, "Could not find isolated AV. RIO BRANCO slot to check")


if __name__ == "__main__":
    unittest.main()
