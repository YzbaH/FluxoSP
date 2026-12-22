"""Refinamentos pontuais do Passo 4:
1. Alagamentos pareados nos mesmos corredores (transitavel vs intransitavel) -> reports/step4/choques_alagamento_pareado.csv
2. CQR anual (calib_cqr = 2022 inteiro, incluindo verao) -> reports/step4/cqr_anual.csv
3. Modelo estrutural de grafo leve na CPU (Graph-VAR / difusao 1-hop e 2-hop) -> reports/step4/grafo_difusao_cpu.csv

Uso: .venv/bin/python -u -m src.models.run_step4_refine
"""
from __future__ import annotations

import time
from datetime import datetime

import lightgbm as lgb
import numpy as np
import pandas as pd
import polars as pl
from sklearn.linear_model import Ridge

from src.models.splits import (
    ADJACENCY_PATH,
    PANEL_PATH,
    PRIMARY_SPLITS,
    PROJECT_ROOT,
    SplitSpec,
    assert_no_leakage,
    get_feature_sets,
    load_schema,
    make_chronological_mask,
    verify_split_ordering,
)
from src.utils.metrics import mae, recall_at_top_k, wape

OUT = PROJECT_ROOT / "reports" / "step4"
ALPHA = 0.10

ANNUAL_CQR_SPLITS: dict[str, SplitSpec] = {
    "train_fit": SplitSpec("train_fit", datetime(2019, 1, 1, 0, 0, 0), datetime(2021, 9, 30, 23, 30, 0)),
    "val_es": SplitSpec("val_es", datetime(2021, 10, 1, 0, 0, 0), datetime(2021, 12, 31, 23, 30, 0)),
    "calib_cqr": SplitSpec("calib_cqr", datetime(2022, 1, 1, 0, 0, 0), datetime(2022, 12, 31, 23, 30, 0)),
    "test": SplitSpec("test", datetime(2023, 1, 1, 0, 0, 0), datetime(2023, 12, 31, 23, 30, 0)),
}

LGB_PARAMS = dict(
    learning_rate=0.05,
    num_leaves=63,
    min_data_in_leaf=100,
    feature_fraction=0.8,
    bagging_fraction=0.8,
    bagging_freq=1,
    lambda_l2=1.0,
    verbose=-1,
    num_threads=8,
    seed=42,
)


def cqr_qhat(q_lo: np.ndarray, q_hi: np.ndarray, y: np.ndarray, mask: np.ndarray, alpha: float = ALPHA) -> float:
    s = np.maximum(q_lo[mask] - y[mask], y[mask] - q_hi[mask])
    n = len(s)
    if n == 0:
        return 0.0
    level = min(1.0, np.ceil((n + 1) * (1.0 - alpha)) / n)
    return float(np.quantile(s, level))


def run_paired_floods(pl_df: pl.DataFrame) -> None:
    print("\n=== 1. Alagamentos pareados nos mesmos corredores ===", flush=True)
    base = pl_df.select(
        [
            "corridor_id",
            "slot_30min",
            "congestion_t0",
            "nbr_congestion_wmean_t0",
            "hour",
            "dow",
            "is_weekend",
            "is_covid_period",
            "meta_is_cet_outage_day",
            "cge_corridor_active_count",
            "cge_corridor_active_intransitavel",
        ]
    ).sort(["corridor_id", "slot_30min"])

    bl = (
        base.filter(pl.col("meta_is_cet_outage_day") == 0)
        .group_by(["corridor_id", "dow", "hour", "is_covid_period"])
        .agg(
            [
                pl.col("congestion_t0").mean().alias("_bl_cong"),
                pl.col("nbr_congestion_wmean_t0").mean().alias("_bl_nbr"),
            ]
        )
    )
    enriched = (
        base.join(bl, on=["corridor_id", "dow", "hour", "is_covid_period"], how="left")
        .sort(["corridor_id", "slot_30min"])
        .with_columns(
            [
                (pl.col("congestion_t0") - pl.col("_bl_cong")).alias("excesso"),
                (pl.col("nbr_congestion_wmean_t0") - pl.col("_bl_nbr")).alias("excesso_viz"),
                pl.col("cge_corridor_active_count")
                .shift(1)
                .over("corridor_id")
                .fill_null(0)
                .alias("_cge_prev"),
            ]
        )
    )

    offsets = [-60, -30, 0, 30, 60, 90, 120]
    shift_exprs = []
    for off in offsets:
        k = -(off // 30)
        shift_exprs.append(pl.col("excesso").shift(k).over("corridor_id").alias(f"exc_{off}"))
        shift_exprs.append(pl.col("excesso_viz").shift(k).over("corridor_id").alias(f"evz_{off}"))
        shift_exprs.append(
            pl.col("meta_is_cet_outage_day").shift(k).over("corridor_id").fill_null(1).alias(f"out_{off}")
        )
    enriched = enriched.with_columns(shift_exprs)

    onsets = enriched.filter(
        (pl.col("meta_is_cet_outage_day") == 0)
        & (pl.col("is_weekend") == 0)
        & (pl.col("hour").is_between(6, 20))
        & (pl.col("cge_corridor_active_count") > 0)
        & (pl.col("_cge_prev") == 0)
    )

    cids_tr = set(onsets.filter(pl.col("cge_corridor_active_intransitavel") == 0)["corridor_id"].unique().to_list())
    cids_in = set(onsets.filter(pl.col("cge_corridor_active_intransitavel") > 0)["corridor_id"].unique().to_list())
    paired_cids = sorted(cids_tr & cids_in)
    print(f"  corredores com transitavel={len(cids_tr)}, intransitavel={len(cids_in)}, pareados={len(paired_cids)}", flush=True)

    paired = onsets.filter(pl.col("corridor_id").is_in(paired_cids))
    rows = []
    for tipo, cond in [
        ("transitavel", pl.col("cge_corridor_active_intransitavel") == 0),
        ("intransitavel", pl.col("cge_corridor_active_intransitavel") > 0),
    ]:
        sub = paired.filter(cond)
        for off in offsets:
            vals = sub.filter(pl.col(f"out_{off}") == 0).select([f"exc_{off}", f"evz_{off}"]).drop_nulls()
            ec = vals[f"exc_{off}"].to_numpy()
            ev = vals[f"evz_{off}"].to_numpy()
            n = len(ec)
            rows.append(
                {
                    "tipo": tipo,
                    "offset_min": off,
                    "n_corredores_pareados": len(paired_cids),
                    "n_episodios": n,
                    "excesso_corredor_mean": float(ec.mean()) if n else float("nan"),
                    "excesso_corredor_se": float(ec.std(ddof=1) / np.sqrt(n)) if n > 1 else float("nan"),
                    "excesso_vizinhos_mean": float(ev.mean()) if n else float("nan"),
                    "excesso_vizinhos_se": float(ev.std(ddof=1) / np.sqrt(n)) if n > 1 else float("nan"),
                }
            )
    df_out = pd.DataFrame(rows)
    df_out.to_csv(OUT / "choques_alagamento_pareado.csv", index=False)
    print(df_out[df_out["offset_min"].isin([-60, 0, 30, 60, 90])].round(1).to_string(index=False), flush=True)


def run_annual_cqr(df_act: pd.DataFrame, all_feats: list[str]) -> None:
    print("\n=== 2. CQR Anual (calib_cqr = 2022 inteiro, incluindo verao) ===", flush=True)
    verify_split_ordering(ANNUAL_CQR_SPLITS, ["train_fit", "val_es", "calib_cqr", "test"])

    X_all = df_act[all_feats].to_numpy(dtype=np.float32)
    slot_ts = df_act["slot_30min"]
    t0 = df_act["congestion_t0"].to_numpy(dtype=np.float32)
    is_heavy = df_act["is_heavy_rain"].to_numpy().astype(bool)
    hour = df_act["hour"].to_numpy()
    pos_t0 = t0 > 0

    rows = []
    for h in (30, 60):
        y = df_act[f"target_t{h}"].to_numpy(dtype=np.float32)
        m_tr = make_chronological_mask(slot_ts, ANNUAL_CQR_SPLITS["train_fit"], h, y) & pos_t0
        m_va = make_chronological_mask(slot_ts, ANNUAL_CQR_SPLITS["val_es"], h, y) & pos_t0
        m_cal = make_chronological_mask(slot_ts, ANNUAL_CQR_SPLITS["calib_cqr"], h, y) & pos_t0
        m_te = make_chronological_mask(slot_ts, ANNUAL_CQR_SPLITS["test"], h, y) & pos_t0
        print(
            f"  h={h}: tr={m_tr.sum():,} va={m_va.sum():,} cal={m_cal.sum():,} (chuva={(m_cal & is_heavy).sum()}) te={m_te.sum():,} (chuva={(m_te & is_heavy).sum()})",
            flush=True,
        )

        dt_lo = lgb.Dataset(X_all[m_tr], label=y[m_tr], free_raw_data=False)
        dv_lo = lgb.Dataset(X_all[m_va], label=y[m_va], reference=dt_lo, free_raw_data=False)
        m_lo = lgb.train(
            dict(LGB_PARAMS, objective="quantile", alpha=ALPHA / 2),
            dt_lo,
            500,
            valid_sets=[dv_lo],
            callbacks=[lgb.early_stopping(35, verbose=False)],
        )
        m_hi = lgb.train(
            dict(LGB_PARAMS, objective="quantile", alpha=1.0 - ALPHA / 2),
            dt_lo,
            500,
            valid_sets=[dv_lo],
            callbacks=[lgb.early_stopping(35, verbose=False)],
        )

        qlo_cal = m_lo.predict(X_all[m_cal], num_threads=8)
        qhi_cal = m_hi.predict(X_all[m_cal], num_threads=8)
        qlo_cal, qhi_cal = np.minimum(qlo_cal, qhi_cal), np.maximum(qlo_cal, qhi_cal)
        y_cal = y[m_cal]
        hv_cal = is_heavy[m_cal]

        q_glob = cqr_qhat(qlo_cal, qhi_cal, y_cal, np.ones(len(y_cal), dtype=bool))
        q_dry = cqr_qhat(qlo_cal, qhi_cal, y_cal, ~hv_cal)
        q_wet = cqr_qhat(qlo_cal, qhi_cal, y_cal, hv_cal)
        print(f"  CQR anual h={h}: qhat global={q_glob:.1f} seco={q_dry:.1f} chuva={q_wet:.1f}", flush=True)

        qlo_te = m_lo.predict(X_all[m_te], num_threads=8)
        qhi_te = m_hi.predict(X_all[m_te], num_threads=8)
        qlo_te, qhi_te = np.minimum(qlo_te, qhi_te), np.maximum(qlo_te, qhi_te)
        y_te = y[m_te]
        hv_te = is_heavy[m_te]
        hr_te = hour[m_te]
        q_mon_te = np.where(hv_te, q_wet, q_dry)

        variants = {
            "Quantis sem calibrar": (np.clip(qlo_te, 0, None), qhi_te, np.zeros(len(y_te))),
            "CQR global": (np.clip(qlo_te - q_glob, 0, None), qhi_te + q_glob, np.full(len(y_te), q_glob)),
            "CQR Mondrian (seco/chuva)": (np.clip(qlo_te - q_mon_te, 0, None), qhi_te + q_mon_te, q_mon_te),
        }
        slices = {
            "geral": np.ones(len(y_te), dtype=bool),
            "seco": ~hv_te,
            "chuva forte": hv_te,
            "pico manhã (7–9h)": (hr_te >= 7) & (hr_te <= 9),
            "pico tarde (17–19h)": (hr_te >= 17) & (hr_te <= 19),
        }
        for reg_name, smask in slices.items():
            for vname, (lo_v, hi_v, qv) in variants.items():
                rows.append(
                    {
                        "horizonte": h,
                        "regime": reg_name,
                        "metodo": vname,
                        "n": int(smask.sum()),
                        "cobertura": float(np.mean((y_te[smask] >= lo_v[smask]) & (y_te[smask] <= hi_v[smask]))),
                        "largura_m": float(np.mean(hi_v[smask] - lo_v[smask])),
                        "qhat_medio": float(np.mean(qv[smask])),
                    }
                )

    df_out = pd.DataFrame(rows)
    df_out.to_csv(OUT / "cqr_anual.csv", index=False)
    print(df_out[df_out["regime"].isin(["seco", "chuva forte"])].round(3).to_string(index=False), flush=True)


def run_graph_var_cpu(pl_df: pl.DataFrame) -> None:
    print("\n=== 3. Graph-VAR leve na CPU (difusao 1-hop e 2-hop) ===", flush=True)
    # Ordenar por slot e corredor para montar matriz densa (T x 60)
    corridors = sorted(pl_df["corridor_id"].unique().to_list())
    n_c = len(corridors)
    cid_to_idx = {c: i for i, c in enumerate(corridors)}

    adj = pl.read_parquet(ADJACENCY_PATH, columns=["src_corridor_id", "dst_corridor_id", "weight"])
    A = np.zeros((n_c, n_c), dtype=np.float32)
    for src, dst, w in adj.iter_rows():
        if src in cid_to_idx and dst in cid_to_idx and src != dst:
            # dst recebe influencia de src: linha dst, coluna src
            A[cid_to_idx[dst], cid_to_idx[src]] += float(w)
    row_sums = A.sum(axis=1, keepdims=True)
    A = np.divide(A, row_sums, out=np.zeros_like(A), where=row_sums > 0)

    A2 = A @ A
    np.fill_diagonal(A2, 0.0)
    row_sums2 = A2.sum(axis=1, keepdims=True)
    A2 = np.divide(A2, row_sums2, out=np.zeros_like(A2), where=row_sums2 > 0)
    print(f"  Adjacencia carregada: {n_c} nos, {(A > 0).sum()} arestas 1-hop, {(A2 > 0).sum()} arestas 2-hop", flush=True)

    # Construir matriz densa Y (T x n_c) alinhada
    sub = pl_df.select(
        [
            "corridor_id",
            "slot_30min",
            "congestion_t0",
            "congestion_lag_30m",
            "congestion_lag_60m",
            "congestion_diff_30m",
            "hour_sin",
            "hour_cos",
            "is_heavy_rain",
            "is_weekend",
            "hour",
            "meta_is_cet_outage_day",
            "target_t30",
            "target_t60",
            "target_t90",
            "target_t120",
        ]
    ).sort(["slot_30min", "corridor_id"])

    n_rows = len(sub)
    n_t = n_rows // n_c
    assert n_t * n_c == n_rows, "Grade nao retangular!"

    Y = sub["congestion_t0"].to_numpy().astype(np.float32).reshape(n_t, n_c)
    hop1 = Y @ A.T
    hop2 = Y @ A2.T
    hop1_l30 = np.vstack([np.full((1, n_c), np.nan, dtype=np.float32), hop1[:-1]])
    hop1_l60 = np.vstack([np.full((2, n_c), np.nan, dtype=np.float32), hop1[:-2]])

    # Anexar colunas de difusao e filtrar recorte ativo (uteis 6h-20h, sem outage)
    act_mask = (
        (sub["meta_is_cet_outage_day"].to_numpy() == 0)
        & (sub["is_weekend"].to_numpy() == 0)
        & (sub["hour"].to_numpy() >= 6)
        & (sub["hour"].to_numpy() <= 20)
    )
    # Garantir que features sem NaN (lag_60m, hop1_l60)
    h1_f = hop1.ravel()[act_mask]
    h2_f = hop2.ravel()[act_mask]
    h1_30 = hop1_l30.ravel()[act_mask]
    h1_60 = hop1_l60.ravel()[act_mask]

    df_act = sub.filter(pl.Series(act_mask)).to_pandas()
    df_act["hop1_t0"] = h1_f
    df_act["hop2_t0"] = h2_f
    df_act["hop1_lag30"] = h1_30
    df_act["hop1_lag60"] = h1_60
    df_act["corridor_id"] = df_act["corridor_id"].astype(str)

    ar_cols = ["congestion_t0", "congestion_lag_30m", "congestion_lag_60m", "congestion_diff_30m", "hour_sin", "hour_cos", "is_heavy_rain"]
    gv_cols = ar_cols + ["hop1_t0", "hop2_t0", "hop1_lag30", "hop1_lag60"]
    finite_feats = np.isfinite(df_act[gv_cols].to_numpy(dtype=np.float32)).all(axis=1)
    df_act = df_act.loc[finite_feats].reset_index(drop=True)

    X_ar = df_act[ar_cols].to_numpy(dtype=np.float32)
    X_gv = df_act[gv_cols].to_numpy(dtype=np.float32)
    slot_ts = df_act["slot_30min"]
    t0 = df_act["congestion_t0"].to_numpy(dtype=np.float32)

    rows = []
    alphas = (1.0, 100.0, 1e4, 1e6, 1e8)
    for h in (30, 60, 90, 120):
        y = df_act[f"target_t{h}"].to_numpy(dtype=np.float32)
        m_tr = make_chronological_mask(slot_ts, PRIMARY_SPLITS["train_fit"], h, y)
        m_va = make_chronological_mask(slot_ts, PRIMARY_SPLITS["val_es"], h, y)
        m_te = make_chronological_mask(slot_ts, PRIMARY_SPLITS["test"], h, y)
        delta_tr = y[m_tr] - t0[m_tr]
        y_va, t0_va = y[m_va], t0[m_va]
        y_te, t0_te = y[m_te], t0[m_te]
        slots_te = df_act.loc[m_te, "slot_30min"].to_numpy()
        cids_te = df_act.loc[m_te, "corridor_id"].to_numpy()

        for model_name, X_mat in (("AR-Linear (sem grafo)", X_ar), ("Graph-VAR (1-hop + 2-hop)", X_gv)):
            # Padronizacao ajustada apenas no treino
            mu = X_mat[m_tr].mean(axis=0)
            sd = X_mat[m_tr].std(axis=0)
            sd[sd == 0] = 1.0
            Xtr_s = (X_mat[m_tr] - mu) / sd
            Xva_s = (X_mat[m_va] - mu) / sd
            Xte_s = (X_mat[m_te] - mu) / sd

            best_alpha, best_w, best_m = alphas[0], float("inf"), None
            for a in alphas:
                m = Ridge(alpha=a)
                m.fit(Xtr_s, delta_tr)
                p_va = np.clip(t0_va + m.predict(Xva_s), 0.0, None)
                wv = wape(y_va, p_va)
                if wv < best_w:
                    best_w, best_alpha, best_m = wv, a, m

            p_te = np.clip(t0_te + best_m.predict(Xte_s), 0.0, None)
            r10 = recall_at_top_k(slots_te, y_te, p_te, k=10, corridor_ids=cids_te)["recall_at_k"]
            row = {
                "horizonte": h,
                "modelo": model_name,
                "alpha_ridge": best_alpha,
                "WAPE": float(wape(y_te, p_te)),
                "MAE": float(mae(y_te, p_te)),
                "Recall@10": float(r10),
            }
            rows.append(row)
            print(
                f"  h={h:3d} {model_name:26s} alpha={best_alpha:g} WAPE={row['WAPE']:.4f} MAE={row['MAE']:6.1f} R@10={row['Recall@10']:.4f}",
                flush=True,
            )

    pd.DataFrame(rows).to_csv(OUT / "grafo_difusao_cpu.csv", index=False)


def main() -> None:
    ts0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    schema = load_schema()
    fs = get_feature_sets(schema)
    all_feats = [c for c in fs["all_schema"] if c != "year"]
    assert_no_leakage(all_feats, schema)

    need_cols = list(
        dict.fromkeys(
            ["corridor_id", "slot_30min", "meta_is_cet_outage_day", "target_t30", "target_t60"] + fs["all_schema"]
        )
    )
    pl_df = (
        pl.read_parquet(PANEL_PATH, columns=need_cols)
        .sort(["corridor_id", "slot_30min"])
        .with_columns(
            [
                pl.col("congestion_t0").shift(-3).over("corridor_id").alias("target_t90"),
                pl.col("congestion_t0").shift(-4).over("corridor_id").alias("target_t120"),
            ]
        )
    )
    print(f"Painel carregado: {pl_df.shape} ({time.time() - ts0:.1f}s)", flush=True)

    run_paired_floods(pl_df)
    run_graph_var_cpu(pl_df)

    # Preparar recorte ativo para CQR anual
    act_mask = (
        (pl_df["meta_is_cet_outage_day"].to_numpy() == 0)
        & (pl_df["is_weekend"].to_numpy() == 0)
        & (pl_df["hour"].to_numpy() >= 6)
        & (pl_df["hour"].to_numpy() <= 20)
    )
    df_act = pl_df.filter(pl.Series(act_mask)).to_pandas()
    del pl_df
    for c in df_act.columns:
        if df_act[c].dtype == "float64":
            df_act[c] = df_act[c].astype("float32")
    df_act["corridor_id"] = df_act["corridor_id"].astype(str)
    run_annual_cqr(df_act, all_feats)

    print(f"\nRefinamentos concluidos em {time.time() - ts0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
