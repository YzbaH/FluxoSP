"""Passo 3: treina os modelos (sazonal, LGBM local, LGBM com vizinhos, CQR) e salva previsoes.

Uso: .venv/bin/python -m src.models.run_step3
Saidas em reports/step3/: preds_t{30,60}.parquet, importancias.csv
Divisao cronologica: treino < validacao (early stopping) < calibracao CQR < teste 2023.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import polars as pl
import lightgbm as lgb

from src.models.seasonality import compute_rolling_seasonality
from src.models.splits import (
    PANEL_PATH, PRIMARY_SPLITS, PROJECT_ROOT, get_feature_sets, load_schema, make_chronological_mask,
)

OUT = PROJECT_ROOT / "reports" / "step3"
ALPHA = 0.10
STRIDE = 2  # usa 1 de cada 2 slots no treino (velocidade)
PARAMS = dict(learning_rate=0.05, num_leaves=63, min_data_in_leaf=200, feature_fraction=0.8,
              bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, verbose=-1, num_threads=8)


def fit(X, y, Xv, yv, obj="regression", alpha=None):
    p = dict(PARAMS, objective=obj)
    if alpha is not None:
        p["alpha"] = alpha
    dt, dv = lgb.Dataset(X, y), lgb.Dataset(Xv, yv)
    return lgb.train(p, dt, 600, valid_sets=[dv], callbacks=[lgb.early_stopping(40, verbose=False)])


def cqr_adjust(q_lo, q_hi, y, mask_calib):
    """Quantil conforme (CQR) das notas s = max(lo - y, y - hi)."""
    s = np.maximum(q_lo[mask_calib] - y[mask_calib], y[mask_calib] - q_hi[mask_calib])
    n = len(s)
    return float(np.quantile(s, min(1.0, np.ceil((n + 1) * (1 - ALPHA)) / n))) if n else 0.0


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    schema = load_schema()
    fs = get_feature_sets(schema)
    cols = ["corridor_id", "slot_30min", "meta_is_cet_outage_day", "target_t30", "target_t60"] + fs["all_schema"]
    cols = list(dict.fromkeys(cols))
    pl_df = pl.read_parquet(PANEL_PATH, columns=cols)
    # ordenacao do painel precisa ser mantida para o baseline sazonal (alinhado por linha)
    df = pl_df.to_pandas()
    for c in df.columns:
        if df[c].dtype == "float64":
            df[c] = df[c].astype("float32")
    df["corridor_id"] = df["corridor_id"].astype(str)
    outage = df["meta_is_cet_outage_day"].to_numpy().astype(bool)
    imp_rows = []

    for h in (30, 60):
        tgt = f"target_t{h}"
        y = df[tgt].to_numpy(dtype=np.float32)
        df["pred_sazonal"] = compute_rolling_seasonality(pl_df, h)
        masks = {k: make_chronological_mask(df["slot_30min"], s, h, y) & ~outage
                 for k, s in PRIMARY_SPLITS.items()}
        masks["test_all"] = make_chronological_mask(df["slot_30min"], PRIMARY_SPLITS["test"], h, y)
        tr = masks["train_fit"] & (np.arange(len(df)) % STRIDE == 0)
        va = masks["val_es"]
        print(f"h={h}: treino={tr.sum():,} val={va.sum():,} calib={masks['calib_cqr'].sum():,} teste={masks['test_all'].sum():,}", flush=True)

        for name, feats in (("local", fs["local"]), ("grafo", fs["all_schema"])):
            m = fit(df.loc[tr, feats], y[tr], df.loc[va, feats], y[va])
            df[f"pred_{name}"] = m.predict(df[feats], num_threads=8).clip(0)
            for f, g in zip(feats, m.feature_importance("gain")):
                imp_rows.append(dict(horizonte=h, modelo=name, feature=f, ganho=float(g)))
            print(f"  {name}: {m.best_iteration} arvores", flush=True)

        feats = fs["all_schema"]
        lo = fit(df.loc[tr, feats], y[tr], df.loc[va, feats], y[va], "quantile", ALPHA / 2)
        hi = fit(df.loc[tr, feats], y[tr], df.loc[va, feats], y[va], "quantile", 1 - ALPHA / 2)
        qlo, qhi = lo.predict(df[feats], num_threads=8), hi.predict(df[feats], num_threads=8)
        qlo, qhi = np.minimum(qlo, qhi), np.maximum(qlo, qhi)
        cal = masks["calib_cqr"]
        heavy = df["is_heavy_rain"].to_numpy().astype(bool)
        q_glob = cqr_adjust(qlo, qhi, y, cal)
        q_dry = cqr_adjust(qlo, qhi, y, cal & ~heavy)
        q_wet = cqr_adjust(qlo, qhi, y, cal & heavy)
        print(f"  CQR: global={q_glob:.1f} seco={q_dry:.1f} chuva={q_wet:.1f} (n chuva calib={(cal & heavy).sum()})", flush=True)
        q_mon = np.where(heavy, q_wet, q_dry)
        df["lo_bruto"], df["hi_bruto"] = qlo.clip(0), qhi
        df["lo_global"], df["hi_global"] = (qlo - q_glob).clip(0), qhi + q_glob
        df["lo_mondrian"], df["hi_mondrian"] = (qlo - q_mon).clip(0), qhi + q_mon

        keep = masks["test_all"] | masks["calib_cqr"]
        out = df.loc[keep, ["corridor_id", "slot_30min", "hour", "is_heavy_rain", "is_covid_period",
                            "meta_is_cet_outage_day", "pred_sazonal", "pred_local", "pred_grafo",
                            "lo_bruto", "hi_bruto", "lo_global", "hi_global", "lo_mondrian", "hi_mondrian",
                            "congestion_t0"]].copy()
        out["y"] = y[keep]
        out["conjunto"] = np.where(masks["test_all"][keep], "teste", "calibracao")
        out["qhat_global"], out["qhat_seco"], out["qhat_chuva"] = q_glob, q_dry, q_wet
        out.to_parquet(OUT / f"preds_t{h}.parquet", index=False)

    pd.DataFrame(imp_rows).to_csv(OUT / "importancias.csv", index=False)
    print("ok")


if __name__ == "__main__":
    main()
