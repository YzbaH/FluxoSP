"""Testes automatizados para os Passos 3 e 4 (métricas, causalidade, artefatos e notebooks)."""
from __future__ import annotations

import unittest
from datetime import datetime
from pathlib import Path

import nbformat
import numpy as np
import pandas as pd
import polars as pl

from src.models.seasonality import compute_rolling_seasonality
from src.models.splits import (
    PRIMARY_SPLITS,
    PROJECT_ROOT,
    SplitSpec,
    assert_no_leakage,
    get_feature_sets,
    load_schema,
    make_chronological_mask,
    verify_split_ordering,
)
from src.utils.metrics import (
    empirical_coverage,
    mae,
    mean_interval_width,
    pinball_loss,
    recall_at_top_k,
    rmse,
    wape,
)


class TestStep3Step4Metrics(unittest.TestCase):
    def test_point_metrics_and_edge_cases(self) -> None:
        self.assertAlmostEqual(wape([10, 20], [12, 18]), 4.0 / 30.0)
        self.assertTrue(np.isnan(wape([0, 0], [1, 2])))
        self.assertTrue(np.isnan(wape([], [])))
        self.assertAlmostEqual(mae([1, 5], [2, 3]), 1.5)
        self.assertAlmostEqual(rmse([0, 4], [0, 1]), np.sqrt(4.5))
        self.assertAlmostEqual(pinball_loss([10, 10], [8, 12], alpha=0.5), 1.0)
        self.assertAlmostEqual(empirical_coverage([5, 15], [0, 0], [10, 10]), 0.5)
        self.assertAlmostEqual(mean_interval_width([0, 2], [10, 8]), 8.0)

    def test_recall_at_top_k_deterministic(self) -> None:
        slots = ["2023-01-01 08:00"] * 4
        cids = ["A", "B", "C", "D"]
        y_true = [100.0, 50.0, 10.0, 0.0]
        y_pred = [90.0, 20.0, 60.0, 0.0]
        res = recall_at_top_k(slots, y_true, y_pred, k=2, corridor_ids=cids, min_positive_corridors=2)
        self.assertAlmostEqual(res["recall_at_k"], 0.5)
        self.assertEqual(res["n_eval_slots"], 1)

        # Slot com todos zeros deve ser ignorado pelo filtro padrao
        res_zero = recall_at_top_k(["s0", "s0"], [0.0, 0.0], [1.0, 0.0], k=1)
        self.assertEqual(res_zero["n_eval_slots"], 0)
        self.assertTrue(np.isnan(res_zero["recall_at_k"]))


class TestStep3Step4LeakageAndCausality(unittest.TestCase):
    def test_assert_no_leakage_rejects_forbidden(self) -> None:
        schema = load_schema()
        fs = get_feature_sets(schema)
        assert_no_leakage(fs["all_schema"], schema)
        for bad in ("meta_is_cet_outage_day", "target_t30", "slot_30min", "corridor_id"):
            with self.assertRaises(ValueError):
                assert_no_leakage(fs["local"] + [bad], schema)

    def test_split_ordering_and_boundary_masks(self) -> None:
        verify_split_ordering(PRIMARY_SPLITS, ["train_fit", "val_es", "calib_cqr", "test"])
        bad_splits = {
            "a": SplitSpec("a", datetime(2022, 1, 1), datetime(2022, 6, 1)),
            "b": SplitSpec("b", datetime(2022, 6, 1), datetime(2022, 12, 1)),
        }
        with self.assertRaises(ValueError):
            verify_split_ordering(bad_splits, ["a", "b"])

        spec = SplitSpec("s", datetime(2022, 1, 1, 0, 0), datetime(2022, 1, 1, 4, 0))
        ts = pd.date_range("2022-01-01 00:00", "2022-01-01 04:00", freq="30min")
        y = np.ones(len(ts), dtype=np.float32)
        for h in (30, 60, 90, 120):
            mask = make_chronological_mask(ts, spec, h, y)
            allowed_targets = ts[mask] + pd.Timedelta(minutes=h)
            self.assertTrue((allowed_targets <= pd.Timestamp(spec.end)).all())

    def test_rolling_seasonality_is_strictly_causal(self) -> None:
        ts = pd.date_range("2022-01-03 08:00", periods=6, freq="7D")
        df_a = pl.DataFrame(
            {
                "corridor_id": ["C1"] * len(ts),
                "slot_30min": ts,
                "congestion_t0": [100.0, 200.0, 300.0, 400.0, 500.0, 600.0],
            }
        )
        df_b = df_a.with_columns(
            pl.when(pl.col("slot_30min") >= ts[4])
            .then(99999.0)
            .otherwise(pl.col("congestion_t0"))
            .alias("congestion_t0")
        )
        # Previsao feita em 2022-01-17 07:30 para t+30 = 2022-01-17 08:00 (ts[2])
        # nao pode mudar quando ts[4:] mudam
        origins = pl.DataFrame(
            {
                "corridor_id": ["C1"] * len(ts),
                "slot_30min": ts - pd.Timedelta(minutes=30),
                "congestion_t0": [100.0, 200.0, 300.0, 400.0, 500.0, 600.0],
            }
        )
        pa = compute_rolling_seasonality(pl.concat([df_a, origins]).sort("slot_30min"), 30, window_weeks=4)
        pb = compute_rolling_seasonality(pl.concat([df_b, origins]).sort("slot_30min"), 30, window_weeks=4)
        full = pl.concat([df_a, origins]).sort("slot_30min")
        past_mask = full["slot_30min"].to_numpy() < np.datetime64(ts[4])
        np.testing.assert_allclose(pa[past_mask], pb[past_mask], rtol=0, atol=1e-6)


class TestStep3Step4ArtifactsAndNotebooks(unittest.TestCase):
    def test_step3_and_step4_csvs_exist_and_nonempty(self) -> None:
        expected = [
            PROJECT_ROOT / "reports/step3/tabela_h1_h2.csv",
            PROJECT_ROOT / "reports/step3/tabela_h3.csv",
            PROJECT_ROOT / "reports/step3/importancias.csv",
            PROJECT_ROOT / "reports/step4/diagnostico_escada.csv",
            PROJECT_ROOT / "reports/step4/regressao_horizontes.csv",
            PROJECT_ROOT / "reports/step4/eventos_h2.csv",
            PROJECT_ROOT / "reports/step4/eventos_importancia_grupos.csv",
            PROJECT_ROOT / "reports/step4/cqr_condicional.csv",
            PROJECT_ROOT / "reports/step4/cqr_anual.csv",
            PROJECT_ROOT / "reports/step4/cqr_exemplo_chuva.csv",
            PROJECT_ROOT / "reports/step4/grafo_difusao_cpu.csv",
            PROJECT_ROOT / "reports/step4/choques_alagamento.csv",
            PROJECT_ROOT / "reports/step4/choques_alagamento_pareado.csv",
            PROJECT_ROOT / "reports/step4/choques_infosiga.csv",
            PROJECT_ROOT / "reports/step4/choques_chuva_onibus.csv",
            PROJECT_ROOT / "reports/step4/piloto_desvio_alagamento.csv",
            PROJECT_ROOT / "reports/step4/piloto_meia_vida_choques.csv",
            PROJECT_ROOT / "reports/step4/piloto_deriva_pesos.csv",
        ]
        for path in expected:
            self.assertTrue(path.exists(), f"Missing artifact: {path}")
            df = pd.read_csv(path)
            self.assertGreater(len(df), 0, f"Empty artifact: {path}")

    def test_step4_figures_exist(self) -> None:
        figs = sorted((PROJECT_ROOT / "reports/figures/notebooks").glob("04_0[1-9]_*.png"))
        self.assertEqual(len(figs), 9, f"Expected 9 figures 04_01..04_09, got {len(figs)}")
        for fig in figs:
            self.assertGreater(fig.stat().st_size, 1000, f"Figure too small: {fig}")

    def test_paper_figures_exist(self) -> None:
        paper_dir = PROJECT_ROOT / "reports/figures/paper"
        arch = paper_dir / "fig_01_arquitetura.png"
        self.assertTrue(arch.exists(), f"Missing architecture diagram: {arch}")
        self.assertGreater(arch.stat().st_size, 50_000, f"Architecture diagram too small: {arch}")
        expected_stems = [
            "fig_02_serie_e_escada",
            "fig_03_h1_regressao_horizontes",
            "fig_04_h2_eventos_grafo",
            "fig_05_h3_cqr_regimes",
            "fig_06_estudo_choques",
            "fig_07_chuva_faixas_onibus",
            "fig_08_mapa_corredores_sp",
            "fig_09_piloto_pesquisa",
        ]
        for stem in expected_stems:
            for ext in (".png", ".pdf"):
                p = paper_dir / f"{stem}{ext}"
                self.assertTrue(p.exists(), f"Missing paper figure: {p}")
                self.assertGreater(p.stat().st_size, 5_000, f"Paper figure too small: {p}")

    def test_all_four_notebooks_valid_and_error_free(self) -> None:
        nbs = [
            PROJECT_ROOT / "notebooks/01_limpeza_infosiga.ipynb",
            PROJECT_ROOT / "notebooks/02_limpeza_inmet.ipynb",
            PROJECT_ROOT / "notebooks/03_modelagem_e_avaliacao.ipynb",
            PROJECT_ROOT / "notebooks/04_analise_aprofundada.ipynb",
        ]
        for nb_path in nbs:
            self.assertTrue(nb_path.exists(), f"Missing notebook: {nb_path}")
            nb = nbformat.read(nb_path, as_version=4)
            code_cells = [c for c in nb.cells if c.cell_type == "code"]
            self.assertGreater(len(code_cells), 0, f"No code cells in {nb_path}")
            executed = [c for c in code_cells if c.get("execution_count") is not None]
            self.assertEqual(len(executed), len(code_cells), f"Unexecuted code cell in {nb_path}")
            for cell in code_cells:
                for out in cell.get("outputs", []):
                    self.assertNotEqual(out.get("output_type"), "error", f"Error output in {nb_path}")


if __name__ == "__main__":
    unittest.main()
