"""Piloto rapido dos 3 experimentos de pesquisa:
- #4 Desvio de fila em alagamentos pareados (38 corredores) -> reports/step4/piloto_desvio_alagamento.csv
- #6 Meia-vida pos-choque ate +240 min -> reports/step4/piloto_meia_vida_choques.csv
- #8 Deriva temporal (Monitrans) com pesos exponenciais no LGBM Residual L1 -> reports/step4/piloto_deriva_pesos.csv

Uso: .venv/bin/python -u -m src.models.run_step5_piloto
"""
from __future__ import annotations

import time
import numpy as np
import pandas as pd
import polars as pl
import lightgbm as lgb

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
OFFSETS = [-60, -30, 0, 30, 60, 90, 120, 150, 180, 210, 240]
STRIDE = 2

LGB_PARAMS = dict(
    objective="regression_l1",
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


def compute_half_life(offsets: list[int], means: list[float]) -> tuple[int, float, str, float, float]:
    """Retorna (offset_pico, pico_m, meia_vida_str, pct_120m, pct_240m)."""
    post = [(o, m) for o, m in zip(offsets, means) if o >= 0 and np.isfinite(m)]
    peak_off, peak_val = max(post, key=lambda x: x[1])
    if peak_val <= 0:
        return peak_off, peak_val, "n/a", float("nan"), float("nan")
    target = 0.5 * peak_val
    hl_str = f">{offsets[-1] - peak_off} min"
    after_peak = [(o, m) for o, m in post if o >= peak_off]
    for (o0, m0), (o1, m1) in zip(after_peak[:-1], after_peak[1:]):
        if m0 >= target and m1 < target:
            frac = (m0 - target) / max(m0 - m1, 1e-9)
            t_cross = o0 + frac * (o1 - o0)
            hl_str = f"{t_cross - peak_off:.0f} min"
            break
    m_map = dict(zip(offsets, means))
    pct120 = 100.0 * m_map[120] / peak_val if np.isfinite(m_map.get(120, np.nan)) else float("nan")
    pct240 = 100.0 * m_map[240] / peak_val if np.isfinite(m_map.get(240, np.nan)) else float("nan")
    return peak_off, peak_val, hl_str, pct120, pct240


def run_shocks_experiments(pl_df: pl.DataFrame) -> None:
    print("\n=== Experimento #4: Desvio de fila em alagamentos pareados ===", flush=True)
    base = pl_df.select(
        [
            "corridor_id",
            "slot_30min",
            "congestion_t0",
            "nbr_congestion_wmean_t0",
            "rain_1h",
            "rain_3h",
            "hour",
            "dow",
            "is_weekend",
            "is_covid_period",
            "meta_is_cet_outage_day",
            "cge_corridor_active_count",
            "cge_corridor_active_intransitavel",
            "infosiga_victim_1h",
            "infosiga_notificacao_1h",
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
                pl.col("cge_corridor_active_count").shift(1).over("corridor_id").fill_null(0).alias("_cge_prev"),
                pl.col("infosiga_victim_1h").shift(1).over("corridor_id").fill_null(0).alias("_vic_prev"),
                pl.col("infosiga_notificacao_1h").shift(1).over("corridor_id").fill_null(0).alias("_not_prev"),
            ]
        )
    )

    shift_exprs = []
    for off in OFFSETS:
        k = -(off // 30)
        shift_exprs.append(pl.col("excesso").shift(k).over("corridor_id").alias(f"exc_{off}"))
        shift_exprs.append(pl.col("excesso_viz").shift(k).over("corridor_id").alias(f"evz_{off}"))
        shift_exprs.append(pl.col("meta_is_cet_outage_day").shift(k).over("corridor_id").fill_null(1).alias(f"out_{off}"))
    enriched = enriched.with_columns(shift_exprs)

    act = enriched.filter(
        (pl.col("meta_is_cet_outage_day") == 0)
        & (pl.col("is_weekend") == 0)
        & (pl.col("hour").is_between(6, 20))
    )

    # Inicios de alagamento nos 38 corredores pareados
    cge_onsets = act.filter((pl.col("cge_corridor_active_count") > 0) & (pl.col("_cge_prev") == 0))
    cids_tr = set(cge_onsets.filter(pl.col("cge_corridor_active_intransitavel") == 0)["corridor_id"].unique().to_list())
    cids_in = set(cge_onsets.filter(pl.col("cge_corridor_active_intransitavel") > 0)["corridor_id"].unique().to_list())
    paired_cids = sorted(cids_tr & cids_in)
    paired_onsets = cge_onsets.filter(pl.col("corridor_id").is_in(paired_cids))

    rows_desvio = []
    for tipo, cond in [
        ("transitavel", pl.col("cge_corridor_active_intransitavel") == 0),
        ("intransitavel", pl.col("cge_corridor_active_intransitavel") > 0),
    ]:
        sub = paired_onsets.filter(cond)
        # Contexto em t=0 (chuva e horario)
        r1 = float(sub["rain_1h"].mean())
        r3 = float(sub["rain_3h"].mean())
        h_mean = float(sub["hour"].mean())
        frac_pm = float(((sub["hour"] >= 17) & (sub["hour"] <= 19)).mean())
        # Ancora em -60 para calcular salto liquido
        base_m60 = sub.filter(pl.col("out_-60") == 0).select(["exc_-60", "evz_-60"]).drop_nulls()
        ec_m60 = float(base_m60["exc_-60"].mean())
        ev_m60 = float(base_m60["evz_-60"].mean())
        print(f"  {tipo:13s} (n_corr={len(paired_cids)}, n={sub.height}): rain1h={r1:.2f} mm, rain3h={r3:.2f} mm, hora_media={h_mean:.1f}h, frac_pico_tarde={frac_pm*100:.1f}%", flush=True)
        for off in [o for o in OFFSETS if o <= 120]:
            vals = sub.filter(pl.col(f"out_{off}") == 0).select([f"exc_{off}", f"evz_{off}"]).drop_nulls()
            ec = vals[f"exc_{off}"].to_numpy()
            ev = vals[f"evz_{off}"].to_numpy()
            ec_m, ev_m = float(ec.mean()), float(ev.mean())
            dc, dv = ec_m - ec_m60, ev_m - ev_m60
            rows_desvio.append(
                {
                    "tipo": tipo,
                    "offset_min": off,
                    "n_episodios": len(ec),
                    "excesso_corredor_mean": ec_m,
                    "excesso_vizinhos_mean": ev_m,
                    "delta_corredor_vs_m60": dc,
                    "delta_vizinhos_vs_m60": dv,
                    "razao_viz_por_corredor": ev_m / max(ec_m, 1.0),
                    "razao_delta_viz_corredor": dv / max(dc, 1.0) if dc > 1.0 else float("nan"),
                    "rain_1h_mean": r1,
                    "rain_3h_mean": r3,
                    "hour_mean": h_mean,
                    "frac_pico_tarde": frac_pm,
                }
            )
    df_desvio = pd.DataFrame(rows_desvio)
    df_desvio.to_csv(OUT / "piloto_desvio_alagamento.csv", index=False)
    print(df_desvio[df_desvio["offset_min"].isin([-60, 0, 30, 60, 90, 120])][["tipo", "offset_min", "excesso_corredor_mean", "excesso_vizinhos_mean", "delta_corredor_vs_m60", "delta_vizinhos_vs_m60", "razao_viz_por_corredor"]].round(2).to_string(index=False), flush=True)

    # Experimento #6: Meia-vida pos-choque ate +240 min
    print("\n=== Experimento #6: Meia-vida pos-choque (ate +240 min) ===", flush=True)
    shock_groups = [
        ("alagamento_transitavel", paired_onsets.filter(pl.col("cge_corridor_active_intransitavel") == 0)),
        ("alagamento_intransitavel", paired_onsets.filter(pl.col("cge_corridor_active_intransitavel") > 0)),
        ("sinistro_com_vitima", act.filter((pl.col("infosiga_victim_1h") > 0) & (pl.col("_vic_prev") == 0))),
        ("sinistro_notificacao", act.filter((pl.col("infosiga_notificacao_1h") > 0) & (pl.col("infosiga_victim_1h") == 0) & (pl.col("_not_prev") == 0))),
    ]
    rows_hl = []
    for name, sub in shock_groups:
        means_c = []
        tmp = []
        for off in OFFSETS:
            vals = sub.filter(pl.col(f"out_{off}") == 0).select([f"exc_{off}", f"evz_{off}"]).drop_nulls()
            ec = vals[f"exc_{off}"].to_numpy()
            ev = vals[f"evz_{off}"].to_numpy()
            n = len(ec)
            mc = float(ec.mean()) if n else float("nan")
            sc = float(ec.std(ddof=1) / np.sqrt(n)) if n > 1 else float("nan")
            mv = float(ev.mean()) if n else float("nan")
            sv = float(ev.std(ddof=1) / np.sqrt(n)) if n > 1 else float("nan")
            means_c.append(mc)
            tmp.append((off, n, mc, sc, mv, sv))
        peak_off, peak_val, hl_str, pct120, pct240 = compute_half_life(OFFSETS, means_c)
        print(f"  {name:26s} n~{tmp[2][1]:6d} | pico=+{peak_off}m ({peak_val:.1f} m) | meia-vida={hl_str} | rest_120m={pct120:.1f}% | rest_240m={pct240:.1f}%", flush=True)
        for off, n, mc, sc, mv, sv in tmp:
            rows_hl.append(
                {
                    "choque": name,
                    "offset_min": off,
                    "n": n,
                    "excesso_mean": mc,
                    "excesso_se": sc,
                    "excesso_viz_mean": mv,
                    "excesso_viz_se": sv,
                    "offset_pico_min": peak_off,
                    "pico_m": peak_val,
                    "meia_vida_min": hl_str,
                    "pct_restante_120m": pct120,
                    "pct_restante_240m": pct240,
                }
            )
    pd.DataFrame(rows_hl).to_csv(OUT / "piloto_meia_vida_choques.csv", index=False)


def run_drift_weights(pl_df: pl.DataFrame, all_feats: list[str]) -> None:
    print("\n=== Experimento #8: Deriva do Monitrans (pesos exponenciais) ===", flush=True)
    act_mask = (
        (pl_df["meta_is_cet_outage_day"].to_numpy() == 0)
        & (pl_df["is_weekend"].to_numpy() == 0)
        & (pl_df["hour"].to_numpy() >= 6)
        & (pl_df["hour"].to_numpy() <= 20)
    )
    df = pl_df.filter(pl.Series(act_mask)).to_pandas()
    for c in df.columns:
        if df[c].dtype == "float64":
            df[c] = df[c].astype("float32")
    df["corridor_id"] = df["corridor_id"].astype(str)

    X_all = df[all_feats].to_numpy(dtype=np.float32)
    slot_ts = df["slot_30min"]
    t0 = df["congestion_t0"].to_numpy(dtype=np.float32)
    idx_arr = np.arange(len(df))
    end_train = pd.Timestamp(PRIMARY_SPLITS["train_fit"].end)
    age_years = np.maximum(0.0, (end_train - slot_ts).dt.total_seconds().to_numpy() / (365.25 * 24 * 3600.0))

    weight_schemes = [
        ("uniforme", np.ones(len(df), dtype=np.float32)),
        ("decaimento_2a", np.exp(-np.log(2.0) * age_years / 2.0).astype(np.float32)),
        ("decaimento_1a", np.exp(-np.log(2.0) * age_years / 1.0).astype(np.float32)),
    ]

    rows = []
    for h in (30, 60, 90, 120):
        y = df[f"target_t{h}"].to_numpy(dtype=np.float32)
        m_tr = make_chronological_mask(slot_ts, PRIMARY_SPLITS["train_fit"], h, y) & (idx_arr % STRIDE == 0)
        m_va = make_chronological_mask(slot_ts, PRIMARY_SPLITS["val_es"], h, y)
        m_te = make_chronological_mask(slot_ts, PRIMARY_SPLITS["test"], h, y)
        d_tr = y[m_tr] - t0[m_tr]
        d_va = y[m_va] - t0[m_va]
        y_te, t0_te = y[m_te], t0[m_te]
        slots_te = slot_ts.loc[m_te].to_numpy()
        cids_te = df.loc[m_te, "corridor_id"].to_numpy()

        for scheme_name, w_full in weight_schemes:
            w_tr = w_full[m_tr]
            w_tr = w_tr / float(w_tr.mean())
            if h == 30:
                print(f"    [{scheme_name}] age={age_years[m_tr].min():.2f}..{age_years[m_tr].max():.2f}a, w_norm={w_tr.min():.2f}..{w_tr.max():.2f}", flush=True)
            dt = lgb.Dataset(X_all[m_tr], label=d_tr, weight=w_tr, free_raw_data=False)
            dv = lgb.Dataset(X_all[m_va], label=d_va, reference=dt, free_raw_data=False)
            m = lgb.train(
                LGB_PARAMS,
                dt,
                500,
                valid_sets=[dv],
                callbacks=[lgb.early_stopping(35, verbose=False)],
            )
            pred = np.clip(t0_te + m.predict(X_all[m_te], num_threads=8), 0.0, None)
            wv = float(wape(y_te, pred))
            mv = float(mae(y_te, pred))
            r10 = float(recall_at_top_k(slots_te, y_te, pred, k=10, corridor_ids=cids_te)["recall_at_k"])
            rows.append(
                {
                    "horizonte": h,
                    "peso": scheme_name,
                    "arvores": m.best_iteration,
                    "WAPE": wv,
                    "MAE": mv,
                    "Recall@10": r10,
                }
            )
            print(f"  h={h:3d} {scheme_name:14s} arv={m.best_iteration:3d} WAPE={wv:.4f} MAE={mv:6.1f} R@10={r10:.4f}", flush=True)

    pd.DataFrame(rows).to_csv(OUT / "piloto_deriva_pesos.csv", index=False)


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

    run_shocks_experiments(pl_df)
    run_drift_weights(pl_df, all_feats)

    print(f"\nPiloto concluido em {time.time() - ts0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
