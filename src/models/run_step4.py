"""Passo 4: analise aprofundada (efeito escada, regressao L1/2-etapas, onset/escalada + H2, CQR condicional, choques).

Uso: .venv/bin/python -u -m src.models.run_step4
Saidas em reports/step4/:
  - diagnostico_escada.csv
  - regressao_horizontes.csv
  - eventos_h2.csv
  - eventos_importancia_grupos.csv
  - cqr_condicional.csv
  - cqr_exemplo_chuva.csv
  - choques_alagamento.csv
  - choques_infosiga.csv
  - choques_chuva_onibus.csv
"""
from __future__ import annotations

import time
import numpy as np
import pandas as pd
import polars as pl
import lightgbm as lgb
from sklearn.metrics import average_precision_score, roc_auc_score

from src.models.seasonality import compute_rolling_seasonality
from src.models.splits import (
    PANEL_PATH,
    PRIMARY_SPLITS,
    PROJECT_ROOT,
    assert_no_leakage,
    get_feature_sets,
    load_schema,
    make_chronological_mask,
)
from src.utils.metrics import mae, recall_at_top_k, wape

OUT = PROJECT_ROOT / "reports" / "step4"
ALPHA = 0.10
HORIZONS_REG = (30, 60, 90, 120)
HORIZONS_EVT = (30, 60, 120)
HORIZONS_CQR = (30, 60)
STRIDE_REG = 2  # subamostragem so no train_fit de regressao para velocidade

BASE_PARAMS = dict(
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


def fit_lgb(
    X_tr: np.ndarray | pd.DataFrame,
    y_tr: np.ndarray,
    X_va: np.ndarray | pd.DataFrame,
    y_va: np.ndarray,
    objective: str = "regression",
    metric: str | None = None,
    alpha: float | None = None,
    num_boost_round: int = 500,
    early_stopping: int = 35,
) -> lgb.Booster:
    params = dict(BASE_PARAMS, objective=objective)
    if metric is not None:
        params["metric"] = metric
    if alpha is not None:
        params["alpha"] = alpha
    dt = lgb.Dataset(X_tr, label=y_tr, free_raw_data=False)
    dv = lgb.Dataset(X_va, label=y_va, reference=dt, free_raw_data=False)
    return lgb.train(
        params,
        dt,
        num_boost_round=num_boost_round,
        valid_sets=[dv],
        callbacks=[lgb.early_stopping(early_stopping, verbose=False)],
    )


def cqr_qhat(q_lo: np.ndarray, q_hi: np.ndarray, y: np.ndarray, mask: np.ndarray, alpha: float = ALPHA) -> float:
    s = np.maximum(q_lo[mask] - y[mask], y[mask] - q_hi[mask])
    n = len(s)
    if n == 0:
        return 0.0
    level = min(1.0, np.ceil((n + 1) * (1.0 - alpha)) / n)
    return float(np.quantile(s, level))


def eval_point(df_te: pd.DataFrame, y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    r = recall_at_top_k(
        df_te["slot_30min"].to_numpy(),
        y_true,
        y_pred,
        k=10,
        corridor_ids=df_te["corridor_id"].to_numpy(),
    )
    return {
        "WAPE": float(wape(y_true, y_pred)),
        "MAE": float(mae(y_true, y_pred)),
        "Recall@10": float(r["recall_at_k"]),
    }


def eval_binary_topk(y_true: np.ndarray, y_prob: np.ndarray, frac: float = 0.05) -> dict[str, float]:
    n = len(y_true)
    pos = int(y_true.sum())
    base_rate = pos / n if n else float("nan")
    pr_auc = float(average_precision_score(y_true, y_prob)) if 0 < pos < n else float("nan")
    roc_auc = float(roc_auc_score(y_true, y_prob)) if 0 < pos < n else float("nan")
    k = max(1, int(np.ceil(n * frac)))
    top_idx = np.argpartition(y_prob, -k)[-k:]
    tp_top = float(y_true[top_idx].sum())
    rec_top = tp_top / pos if pos > 0 else float("nan")
    prec_top = tp_top / k if k > 0 else float("nan")
    return {
        "n_test": n,
        "n_pos": pos,
        "base_rate": base_rate,
        "PR_AUC": pr_auc,
        "ROC_AUC": roc_auc,
        "Recall@Top5%": rec_top,
        "Precision@Top5%": prec_top,
    }


def run_block1_staircase(pl_df: pl.DataFrame) -> None:
    print("\n=== Bloco 1: Diagnostico da serie escada ===", flush=True)
    rows = []
    t23 = pl_df.filter(
        (pl.col("slot_30min").dt.year() == 2023) & (pl.col("meta_is_cet_outage_day") == 0)
    )
    slices = [
        ("painel_completo", t23),
        ("ativo_uteis_6_20h", t23.filter((pl.col("is_weekend") == 0) & (pl.col("hour").is_between(6, 20)))),
    ]
    for recorte, sub in slices:
        t0 = sub["congestion_t0"].to_numpy().astype(np.float64)
        for h in HORIZONS_REG:
            y = sub[f"target_t{h}"].to_numpy().astype(np.float64)
            valid = np.isfinite(y)
            yv, t0v = y[valid], t0[valid]
            pos_t0 = t0v > 0
            frac_zero_y = float(np.mean(yv == 0))
            frac_eq_pos = float(np.mean(yv[pos_t0] == t0v[pos_t0])) if pos_t0.any() else float("nan")
            frac_eq_all = float(np.mean(yv == t0v))
            rows.append(
                {
                    "recorte": recorte,
                    "horizonte": h,
                    "n": int(valid.sum()),
                    "n_t0_pos": int(pos_t0.sum()),
                    "frac_zero_y": frac_zero_y,
                    "frac_eq_all": frac_eq_all,
                    "frac_eq_dado_t0_pos": frac_eq_pos,
                    "WAPE_pers_geral": float(wape(yv, t0v)),
                    "WAPE_pers_t0_pos": float(wape(yv[pos_t0], t0v[pos_t0])),
                }
            )
    res = pd.DataFrame(rows)
    res.to_csv(OUT / "diagnostico_escada.csv", index=False)
    print(res.round(4).to_string(index=False), flush=True)


def run_block5_shocks(pl_df: pl.DataFrame) -> None:
    print("\n=== Bloco 5: Estudo de choques e eventos (2019-2023) ===", flush=True)
    # Ordenar garantido por corredor e tempo
    base = pl_df.select(
        [
            "corridor_id",
            "slot_30min",
            "congestion_t0",
            "nbr_congestion_wmean_t0",
            "corridor_length_km",
            "hour",
            "dow",
            "is_weekend",
            "is_heavy_rain",
            "is_covid_period",
            "meta_is_cet_outage_day",
            "has_active_bus_corridor",
            "cge_corridor_active_count",
            "cge_corridor_active_intransitavel",
            "infosiga_victim_1h",
            "infosiga_notificacao_1h",
        ]
    ).sort(["corridor_id", "slot_30min"])

    # Baseline por (corridor_id, dow, hour, is_covid_period) sem outage
    valid_base = base.filter(pl.col("meta_is_cet_outage_day") == 0)
    bl = valid_base.group_by(["corridor_id", "dow", "hour", "is_covid_period"]).agg(
        [
            pl.col("congestion_t0").mean().alias("_bl_cong"),
            pl.col("nbr_congestion_wmean_t0").mean().alias("_bl_nbr"),
        ]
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

    # Shifts de excesso e excesso_viz nos offsets desejados
    offsets_cge = [-60, -30, 0, 30, 60, 90, 120]
    shift_exprs = []
    for off in offsets_cge:
        k = -(off // 30)  # off=+30 => shift(-1)
        shift_exprs.append(pl.col("excesso").shift(k).over("corridor_id").alias(f"exc_{off}"))
        shift_exprs.append(pl.col("excesso_viz").shift(k).over("corridor_id").alias(f"evz_{off}"))
        shift_exprs.append(
            pl.col("meta_is_cet_outage_day").shift(k).over("corridor_id").fill_null(1).alias(f"out_{off}")
        )
    enriched = enriched.with_columns(shift_exprs)

    act = enriched.filter(
        (pl.col("meta_is_cet_outage_day") == 0)
        & (pl.col("is_weekend") == 0)
        & (pl.col("hour").is_between(6, 20))
    )

    # 5a. Alagamentos (inicio de episodio no corredor)
    onsets_cge = act.filter((pl.col("cge_corridor_active_count") > 0) & (pl.col("_cge_prev") == 0))
    rows_cge = []
    for tipo, cond in [
        ("transitavel", pl.col("cge_corridor_active_intransitavel") == 0),
        ("intransitavel", pl.col("cge_corridor_active_intransitavel") > 0),
    ]:
        sub = onsets_cge.filter(cond)
        for off in offsets_cge:
            vals = sub.filter(pl.col(f"out_{off}") == 0).select([f"exc_{off}", f"evz_{off}"]).drop_nulls()
            ec = vals[f"exc_{off}"].to_numpy()
            ev = vals[f"evz_{off}"].to_numpy()
            n = len(ec)
            rows_cge.append(
                {
                    "tipo": tipo,
                    "offset_min": off,
                    "n_episodios": n,
                    "excesso_corredor_mean": float(ec.mean()) if n else float("nan"),
                    "excesso_corredor_se": float(ec.std(ddof=1) / np.sqrt(n)) if n > 1 else float("nan"),
                    "excesso_vizinhos_mean": float(ev.mean()) if n else float("nan"),
                    "excesso_vizinhos_se": float(ev.std(ddof=1) / np.sqrt(n)) if n > 1 else float("nan"),
                }
            )
    df_cge = pd.DataFrame(rows_cge)
    df_cge.to_csv(OUT / "choques_alagamento.csv", index=False)
    print("  Alagamento CGE-SP (inicio episodio):")
    print(df_cge[df_cge["offset_min"].isin([0, 30, 60])].round(1).to_string(index=False), flush=True)

    # 5b. Sinistros Infosiga
    offsets_info = [0, 30, 60, 90, 120]
    rows_info = []
    info_groups = [
        ("sem_acidente", (pl.col("infosiga_victim_1h") == 0) & (pl.col("infosiga_notificacao_1h") == 0)),
        ("notificacao_sem_vitima", (pl.col("infosiga_notificacao_1h") > 0) & (pl.col("infosiga_victim_1h") == 0)),
        ("com_vitima", pl.col("infosiga_victim_1h") > 0),
    ]
    for grp, cond in info_groups:
        sub = act.filter(cond)
        for off in offsets_info:
            vals = sub.filter(pl.col(f"out_{off}") == 0)[f"exc_{off}"].drop_nulls().to_numpy()
            n = len(vals)
            rows_info.append(
                {
                    "grupo": grp,
                    "offset_min": off,
                    "n": n,
                    "excesso_mean": float(vals.mean()) if n else float("nan"),
                    "excesso_se": float(vals.std(ddof=1) / np.sqrt(n)) if n > 1 else float("nan"),
                }
            )
    df_info = pd.DataFrame(rows_info)
    df_info.to_csv(OUT / "choques_infosiga.csv", index=False)
    print("  Infosiga:")
    print(df_info[df_info["offset_min"].isin([0, 30, 60])].round(1).to_string(index=False), flush=True)

    # 5c. Chuva forte x corredores de onibus
    df_co = (
        act.with_columns(
            (pl.col("congestion_t0") / pl.col("corridor_length_km").clip(lower_bound=0.1)).alias("densidade_m_km")
        )
        .group_by(["hour", "is_heavy_rain", "has_active_bus_corridor"])
        .agg(
            [
                pl.len().alias("n"),
                pl.col("congestion_t0").mean().alias("lentidao_media_m"),
                pl.col("densidade_m_km").mean().alias("densidade_media_m_km"),
                (pl.col("congestion_t0") > 0).mean().alias("taxa_lentidao"),
            ]
        )
        .sort(["hour", "is_heavy_rain", "has_active_bus_corridor"])
        .to_pandas()
    )
    df_co.to_csv(OUT / "choques_chuva_onibus.csv", index=False)
    print(f"  Chuva x onibus: {len(df_co)} linhas salvas", flush=True)


def main() -> None:
    t_start = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    schema = load_schema()
    fs = get_feature_sets(schema)
    all_feats = [c for c in fs["all_schema"] if c != "year"]
    local_feats = [c for c in fs["local"] if c != "year"]
    local_no_city = [c for c in local_feats if c not in ("city_congestion_t0", "city_congestion_lag_30m")]
    graph_no_city = local_no_city + list(fs["graph_only"])

    for label, flist in (
        ("all_no_year", all_feats),
        ("local_no_year", local_feats),
        ("local_no_city", local_no_city),
        ("graph_no_city", graph_no_city),
    ):
        assert_no_leakage(flist, schema)
        print(f"Feature set {label}: {len(flist)} cols", flush=True)

    # Colunas necessarias
    need_cols = list(
        dict.fromkeys(
            [
                "corridor_id",
                "slot_30min",
                "meta_is_cet_outage_day",
                "target_t30",
                "target_t60",
            ]
            + fs["all_schema"]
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
    print(f"Painel carregado: {pl_df.shape} em {time.time() - t_start:.1f}s", flush=True)

    # Bloco 1 e Bloco 5 no painel completo (antes de filtrar recorte ativo)
    run_block1_staircase(pl_df)
    run_block5_shocks(pl_df)

    # Calcular sazonalidade estritamente causal no painel COMPLETO para cada horizonte
    seasonal_full: dict[int, np.ndarray] = {}
    for h in HORIZONS_REG:
        seasonal_full[h] = compute_rolling_seasonality(pl_df, h)
    print(f"Sazonalidade calculada ({time.time() - t_start:.1f}s)", flush=True)

    # Filtrar recorte ativo (dias uteis 6h-20h, sem dias de falha da CET) para modelagem
    active_mask_np = (
        (pl_df["meta_is_cet_outage_day"].to_numpy() == 0)
        & (pl_df["is_weekend"].to_numpy() == 0)
        & (pl_df["hour"].to_numpy() >= 6)
        & (pl_df["hour"].to_numpy() <= 20)
    )
    act_pl = pl_df.filter(pl.Series(active_mask_np))
    seasonal_act = {h: arr[active_mask_np] for h, arr in seasonal_full.items()}
    del pl_df, seasonal_full

    df = act_pl.to_pandas()
    del act_pl
    for c in df.columns:
        if df[c].dtype == "float64":
            df[c] = df[c].astype("float32")
    df["corridor_id"] = df["corridor_id"].astype(str)
    print(f"Recorte ativo (uteis 6-20h, sem outage): {df.shape} ({time.time() - t_start:.1f}s)", flush=True)

    # Pre-alocar matrizes numpy float32 para acelerar LightGBM e poupar RAM
    col_idx = {c: i for i, c in enumerate(all_feats)}
    X_all = df[all_feats].to_numpy(dtype=np.float32, copy=True)
    idx_local = [col_idx[c] for c in local_feats]
    idx_local_nc = [col_idx[c] for c in local_no_city]
    idx_graph_nc = [col_idx[c] for c in graph_no_city]

    slot_ts = df["slot_30min"]
    t0 = df["congestion_t0"].to_numpy(dtype=np.float32)
    is_covid = df["is_covid_period"].to_numpy().astype(bool)
    is_heavy = df["is_heavy_rain"].to_numpy().astype(bool)
    hour = df["hour"].to_numpy()
    idx_arr = np.arange(len(df))

    # ============================================================
    # Bloco 2: Regressao corrigida e horizontes longos (30..120)
    # ============================================================
    print("\n=== Bloco 2: Regressao corrigida e horizontes 30-120 ===", flush=True)
    reg_rows = []
    for h in HORIZONS_REG:
        th = time.time()
        y = df[f"target_t{h}"].to_numpy(dtype=np.float32)
        m_tr_full = make_chronological_mask(slot_ts, PRIMARY_SPLITS["train_fit"], h, y)
        m_tr = m_tr_full & (idx_arr % STRIDE_REG == 0)
        m_va = make_chronological_mask(slot_ts, PRIMARY_SPLITS["val_es"], h, y)
        m_te = make_chronological_mask(slot_ts, PRIMARY_SPLITS["test"], h, y)
        df_te = df.loc[m_te, ["corridor_id", "slot_30min"]]
        y_te = y[m_te]
        t0_te = t0[m_te]
        t0_va = t0[m_va]
        y_va = y[m_va]

        def log_reg(nome: str, pred_te: np.ndarray, extra: dict | None = None) -> None:
            met = eval_point(df_te, y_te, pred_te)
            row = {"horizonte": h, "modelo": nome, **met}
            if extra:
                row.update(extra)
            reg_rows.append(row)
            print(f"  h={h:3d} {nome:26s} WAPE={met['WAPE']:.4f} MAE={met['MAE']:6.1f} R@10={met['Recall@10']:.4f}", flush=True)

        # 1. Sazonal historica
        log_reg("Sazonal historica", seasonal_act[h][m_te])
        # 2. Persistencia
        log_reg("Persistencia", t0_te)
        # 3. LGBM L2 (bruto)
        m_l2 = fit_lgb(X_all[m_tr], y[m_tr], X_all[m_va], y_va, objective="regression")
        log_reg("LGBM L2 (bruto)", np.clip(m_l2.predict(X_all[m_te], num_threads=8), 0, None), {"arvores": m_l2.best_iteration})
        # 4. LGBM L1 (MAE)
        m_l1 = fit_lgb(X_all[m_tr], y[m_tr], X_all[m_va], y_va, objective="regression_l1")
        log_reg("LGBM L1 (MAE)", np.clip(m_l1.predict(X_all[m_te], num_threads=8), 0, None), {"arvores": m_l1.best_iteration})
        # 5. LGBM Residual L1 (delta = y - t0)
        d_tr = y[m_tr] - t0[m_tr]
        d_va = y_va - t0_va
        m_res = fit_lgb(X_all[m_tr], d_tr, X_all[m_va], d_va, objective="regression_l1")
        pred_res = np.clip(t0_te + m_res.predict(X_all[m_te], num_threads=8), 0, None)
        log_reg("LGBM Residual L1", pred_res, {"arvores": m_res.best_iteration})
        # 6. LGBM 2-Etapas (P(y>0) * E[y|y>0])
        yb_tr = (y[m_tr] > 0).astype(np.float32)
        yb_va = (y_va > 0).astype(np.float32)
        m_clf = fit_lgb(X_all[m_tr], yb_tr, X_all[m_va], yb_va, objective="binary", metric="average_precision")
        p_va = m_clf.predict(X_all[m_va], num_threads=8)
        p_te = m_clf.predict(X_all[m_te], num_threads=8)
        pos_tr = m_tr & (y > 0)
        pos_va = m_va & (y > 0)
        m_pos = fit_lgb(X_all[pos_tr], y[pos_tr], X_all[pos_va], y[pos_va], objective="regression_l1")
        yp_va = np.clip(m_pos.predict(X_all[m_va], num_threads=8), 0, None)
        yp_te = np.clip(m_pos.predict(X_all[m_te], num_threads=8), 0, None)
        best_tau, best_w = 0.5, float("inf")
        for tau in (0.2, 0.3, 0.4, 0.5, 0.6, 0.7):
            wv = wape(y_va, np.where(p_va >= tau, yp_va, 0.0))
            if wv < best_w:
                best_w, best_tau = wv, tau
        pred_2s = np.where(p_te >= best_tau, yp_te, 0.0)
        log_reg("LGBM 2-Etapas", pred_2s, {"arvores": m_clf.best_iteration + m_pos.best_iteration, "tau": best_tau})

        # Comparativo sem COVID (2020-2021) em h=60 e h=120
        if h in (60, 120):
            m_tr_nc = m_tr & (~is_covid)
            m_l1_nc = fit_lgb(X_all[m_tr_nc], y[m_tr_nc], X_all[m_va], y_va, objective="regression_l1")
            log_reg(
                "LGBM L1 (sem COVID)",
                np.clip(m_l1_nc.predict(X_all[m_te], num_threads=8), 0, None),
                {"arvores": m_l1_nc.best_iteration},
            )
        print(f"  [h={h} concluido em {time.time() - th:.1f}s]", flush=True)

    pd.DataFrame(reg_rows).to_csv(OUT / "regressao_horizontes.csv", index=False)

    # ============================================================
    # Bloco 3: Onset e Escalada (+1km) + Ablacao H2
    # ============================================================
    print("\n=== Bloco 3: Onset e Escalada (+1km) + Ablacao H2 ===", flush=True)
    # Mapear feature -> grupo
    feat_to_group = {}
    for grp, flist in schema["feature_groups"].items():
        for f in flist:
            feat_to_group[f] = grp

    evt_rows = []
    imp_rows = []
    feat_configs = [
        ("local_sem_cidade", local_no_city, idx_local_nc),
        ("grafo_sem_cidade", graph_no_city, idx_graph_nc),
        ("local", local_feats, idx_local),
        ("grafo", all_feats, list(range(len(all_feats)))),
    ]

    for tarefa in ("onset", "escalada_1km"):
        for h in HORIZONS_EVT:
            th = time.time()
            y = df[f"target_t{h}"].to_numpy(dtype=np.float32)
            m_tr = make_chronological_mask(slot_ts, PRIMARY_SPLITS["train_fit"], h, y)
            m_va = make_chronological_mask(slot_ts, PRIMARY_SPLITS["val_es"], h, y)
            m_te = make_chronological_mask(slot_ts, PRIMARY_SPLITS["test"], h, y)
            if tarefa == "onset":
                filt = t0 == 0
                yb = (y > 0).astype(np.float32)
            else:
                filt = np.ones(len(df), dtype=bool)
                yb = ((y - t0) >= 1000.0).astype(np.float32)
            m_tr = m_tr & filt
            m_va = m_va & filt
            m_te = m_te & filt
            y_te_b = yb[m_te]

            for cfg_name, flist, col_sel in feat_configs:
                X_tr_s = X_all[m_tr][:, col_sel]
                X_va_s = X_all[m_va][:, col_sel]
                X_te_s = X_all[m_te][:, col_sel]
                m = fit_lgb(
                    X_tr_s, yb[m_tr], X_va_s, yb[m_va], objective="binary", metric="average_precision"
                )
                prob = m.predict(X_te_s, num_threads=8)
                met = eval_binary_topk(y_te_b, prob, frac=0.05)
                evt_rows.append(
                    {
                        "tarefa": tarefa,
                        "horizonte": h,
                        "features": cfg_name,
                        "arvores": m.best_iteration,
                        **met,
                    }
                )
                print(
                    f"  {tarefa:12s} h={h:3d} {cfg_name:18s} PR={met['PR_AUC']:.4f} ROC={met['ROC_AUC']:.4f} R@5%={met['Recall@Top5%']:.4f} base={met['base_rate']:.4f}",
                    flush=True,
                )
                if cfg_name == "grafo" and h in (60, 120):
                    gains = m.feature_importance("gain")
                    total = float(np.sum(gains)) or 1.0
                    grp_sum: dict[str, float] = {}
                    for fname, gval in zip(flist, gains):
                        grp = feat_to_group.get(fname, "other")
                        grp_sum[grp] = grp_sum.get(grp, 0.0) + float(gval)
                    for grp, gval in sorted(grp_sum.items(), key=lambda x: -x[1]):
                        imp_rows.append(
                            {
                                "tarefa": tarefa,
                                "horizonte": h,
                                "grupo": grp,
                                "ganho_pct": 100.0 * gval / total,
                            }
                        )
            print(f"  [{tarefa} h={h} em {time.time() - th:.1f}s]", flush=True)

    pd.DataFrame(evt_rows).to_csv(OUT / "eventos_h2.csv", index=False)
    pd.DataFrame(imp_rows).to_csv(OUT / "eventos_importancia_grupos.csv", index=False)

    # ============================================================
    # Bloco 4: H3 Corrigida — CQR Condicional em Transito Ativo
    # ============================================================
    print("\n=== Bloco 4: CQR Condicional (t0 > 0) ===", flush=True)
    cqr_rows = []
    pos_t0_all = t0 > 0
    for h in HORIZONS_CQR:
        y = df[f"target_t{h}"].to_numpy(dtype=np.float32)
        m_tr = make_chronological_mask(slot_ts, PRIMARY_SPLITS["train_fit"], h, y) & pos_t0_all
        m_va = make_chronological_mask(slot_ts, PRIMARY_SPLITS["val_es"], h, y) & pos_t0_all
        m_cal = make_chronological_mask(slot_ts, PRIMARY_SPLITS["calib_cqr"], h, y) & pos_t0_all
        m_te = make_chronological_mask(slot_ts, PRIMARY_SPLITS["test"], h, y) & pos_t0_all

        n_cal_wet = int((m_cal & is_heavy).sum())
        n_te_wet = int((m_te & is_heavy).sum())
        print(f"  h={h}: tr={m_tr.sum():,} va={m_va.sum():,} cal={m_cal.sum():,} (chuva={n_cal_wet}) te={m_te.sum():,} (chuva={n_te_wet})", flush=True)

        m_lo = fit_lgb(X_all[m_tr], y[m_tr], X_all[m_va], y[m_va], objective="quantile", alpha=ALPHA / 2)
        m_hi = fit_lgb(X_all[m_tr], y[m_tr], X_all[m_va], y[m_va], objective="quantile", alpha=1.0 - ALPHA / 2)
        m_mid = fit_lgb(X_all[m_tr], y[m_tr], X_all[m_va], y[m_va], objective="regression_l1")

        # Predicoes em cal e te
        qlo_cal = m_lo.predict(X_all[m_cal], num_threads=8)
        qhi_cal = m_hi.predict(X_all[m_cal], num_threads=8)
        qlo_cal, qhi_cal = np.minimum(qlo_cal, qhi_cal), np.maximum(qlo_cal, qhi_cal)
        y_cal = y[m_cal]
        hv_cal = is_heavy[m_cal]

        q_glob = cqr_qhat(qlo_cal, qhi_cal, y_cal, np.ones(len(y_cal), dtype=bool))
        q_dry = cqr_qhat(qlo_cal, qhi_cal, y_cal, ~hv_cal)
        q_wet = cqr_qhat(qlo_cal, qhi_cal, y_cal, hv_cal)
        print(f"  CQR h={h}: qhat global={q_glob:.1f} seco={q_dry:.1f} chuva={q_wet:.1f}", flush=True)

        qlo_te = m_lo.predict(X_all[m_te], num_threads=8)
        qhi_te = m_hi.predict(X_all[m_te], num_threads=8)
        qlo_te, qhi_te = np.minimum(qlo_te, qhi_te), np.maximum(qlo_te, qhi_te)
        mid_te = np.clip(m_mid.predict(X_all[m_te], num_threads=8), 0, None)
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
                cov = float(np.mean((y_te[smask] >= lo_v[smask]) & (y_te[smask] <= hi_v[smask])))
                wid = float(np.mean(hi_v[smask] - lo_v[smask]))
                cqr_rows.append(
                    {
                        "horizonte": h,
                        "regime": reg_name,
                        "metodo": vname,
                        "n": int(smask.sum()),
                        "cobertura": cov,
                        "largura_m": wid,
                        "qhat_medio": float(np.mean(qv[smask])),
                    }
                )

        # Salvar exemplo visual de dia de chuva forte em 2023 para h=60
        if h == 60:
            ex = df.loc[m_te, ["corridor_id", "slot_30min", "hour", "is_heavy_rain", "congestion_t0"]].copy()
            ex["y"] = y_te
            ex["pred_l1"] = mid_te
            ex["lo_bruto"], ex["hi_bruto"] = np.clip(qlo_te, 0, None), qhi_te
            ex["lo_global"], ex["hi_global"] = np.clip(qlo_te - q_glob, 0, None), qhi_te + q_glob
            ex["lo_mondrian"], ex["hi_mondrian"] = np.clip(qlo_te - q_mon_te, 0, None), qhi_te + q_mon_te
            ex["date"] = ex["slot_30min"].dt.date
            wet_days = ex[ex["is_heavy_rain"] == 1].groupby("date").size()
            best_day = wet_days.idxmax()
            ex_day = ex[ex["date"] == best_day]
            best_cid = ex_day.groupby("corridor_id")["y"].sum().idxmax()
            ex_plot = ex_day[ex_day["corridor_id"] == best_cid].sort_values("slot_30min").drop(columns=["date"])
            ex_plot.to_csv(OUT / "cqr_exemplo_chuva.csv", index=False)
            print(f"  Exemplo CQR salvo: {best_day} | {best_cid} ({len(ex_plot)} slots)", flush=True)

    df_cqr = pd.DataFrame(cqr_rows)
    df_cqr.to_csv(OUT / "cqr_condicional.csv", index=False)
    print(df_cqr[df_cqr["regime"].isin(["seco", "chuva forte"])].round(3).to_string(index=False), flush=True)

    print(f"\nPasso 4 concluido em {time.time() - t_start:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
