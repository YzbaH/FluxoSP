"""Gera as 7 figuras data-driven minimalistas do FluxoSP (PDF vetorial + PNG 300 DPI).

Princípios:
- Fundo branco puro (#FFFFFF), escala de cinza/grafite e 1 única cor de destaque (#D95F43)
- Sem subtítulos longos, sem rodapés, sem caixas/badges e com rótulos diretos curtos
- Exporta .pdf (fonttype=42) e .png (300 DPI) em reports/figures/paper/

Uso: .venv/bin/python reports/figures/paper/gen_all_paper_figures.py
"""
from __future__ import annotations

from pathlib import Path

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import polars as pl
from matplotlib.cm import ScalarMappable
from matplotlib.colors import LinearSegmentedColormap, Normalize

ROOT = Path(__file__).resolve().parents[3]
R4 = ROOT / "reports" / "step4"
OUT = Path(__file__).resolve().parent
PANEL_PATH = ROOT / "data" / "processed" / "fluxosp_training_panel.parquet"
GEOM_PATH = ROOT / "data" / "processed" / "corridor_geometries.geojson"

# --- Paleta minimalista: cinzas + 1 cor de destaque ---
BG = "#FFFFFF"
INK = "#1F2937"
GRAY = "#6B7280"
MUTED = "#B8C1CC"
LIGHT = "#E2E8F0"
BAND = "#F1F5F9"
ACCENT = "#D95F43"

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Liberation Sans"],
        "font.size": 9.5,
        "axes.facecolor": BG,
        "figure.facecolor": BG,
        "axes.edgecolor": LIGHT,
        "axes.linewidth": 0.7,
        "axes.titlesize": 10.0,
        "axes.titleweight": "bold",
        "axes.titlecolor": INK,
        "axes.labelsize": 9.2,
        "axes.labelcolor": GRAY,
        "xtick.color": GRAY,
        "ytick.color": GRAY,
        "xtick.labelsize": 8.8,
        "ytick.labelsize": 8.8,
        "legend.frameon": False,
        "figure.dpi": 300,
        "savefig.dpi": 300,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
)


def style_axes(ax: plt.Axes, grid_axis: str = "y", hide_all_spines: bool = False) -> None:
    if hide_all_spines:
        ax.spines[["top", "right", "left", "bottom"]].set_visible(False)
    else:
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color(LIGHT)
    ax.tick_params(length=0, pad=6)
    ax.set_axisbelow(True)
    ax.grid(False)
    if grid_axis in ("x", "y"):
        ax.grid(axis=grid_axis, color=LIGHT, linewidth=0.6)


def add_title(fig: plt.Figure, text: str, left: float = 0.06) -> None:
    fig.text(left, 0.945, text, fontsize=12.0, fontweight="bold", color=INK, ha="left", va="top")


def save_fig(fig: plt.Figure, name: str) -> None:
    fc = fig.get_facecolor()
    fig.savefig(OUT / f"{name}.pdf", facecolor=fc)
    fig.savefig(OUT / f"{name}.png", dpi=300, facecolor=fc)
    plt.close(fig)
    print(f"Saved {name}.{{pdf,png}}")


def fmt_pt(val: float, decimals: int = 1) -> str:
    return f"{val:.{decimals}f}".replace(".", ",")


def _spread_positions(values: list[float], min_gap: float) -> list[float]:
    order = np.argsort(values)
    out = np.array(values, dtype=float)
    for k in range(1, len(order)):
        prev_i, cur_i = order[k - 1], order[k]
        if out[cur_i] - out[prev_i] < min_gap:
            out[cur_i] = out[prev_i] + min_gap
    return out.tolist()


def fig02_serie_e_escada() -> None:
    pan = pl.read_parquet(PANEL_PATH, columns=["slot_30min", "congestion_t0"])
    daily = (
        pan.with_columns(pl.col("slot_30min").dt.date().alias("date"))
        .group_by("date")
        .agg(pl.col("congestion_t0").mean().alias("cong"))
        .sort("date")
        .to_pandas()
    )
    daily["date"] = pd.to_datetime(daily["date"])
    daily["roll7"] = daily["cong"].rolling(7, min_periods=1).mean()

    esc = pd.read_csv(R4 / "diagnostico_escada.csv")
    esc_act = esc[esc["recorte"] == "ativo_uteis_6_20h"].sort_values("horizonte")

    fig, axs = plt.subplot_mosaic(
        [["ts", "eq"], ["ts", "wape"]],
        figsize=(10.2, 4.4),
        width_ratios=[1.5, 1.0],
        layout=None,
    )
    fig.subplots_adjust(left=0.068, right=0.965, top=0.815, bottom=0.115, wspace=0.25, hspace=0.40)
    add_title(fig, 'Série histórica e efeito "escada" (CET)', left=0.068)

    ax_ts = axs["ts"]
    style_axes(ax_ts, grid_axis="y")
    ax_ts.axvspan(pd.Timestamp("2020-03-24"), pd.Timestamp("2021-12-31"), color=BAND, zorder=0)
    ax_ts.plot(daily["date"], daily["roll7"], color=INK, lw=1.25, zorder=2)
    ax_ts.axvline(pd.Timestamp("2023-01-01"), color=MUTED, ls="--", lw=1.0, zorder=1)
    ymax = float(daily["roll7"].max())
    ax_ts.text(pd.Timestamp("2021-01-15"), ymax * 0.94, "COVID", fontsize=8.0, color=GRAY, ha="center", va="top")
    ax_ts.text(pd.Timestamp("2023-07-01"), ymax * 0.94, "2023", fontsize=8.0, color=GRAY, ha="center", va="top")
    ax_ts.set_title("Lentidão média (m)", loc="left", pad=8)
    ax_ts.set_ylim(0, ymax * 1.08)
    ax_ts.set_xlim(pd.Timestamp("2018-12-15"), pd.Timestamp("2024-01-15"))

    x = np.arange(len(esc_act))
    h_labels = [f"t+{int(h)}" for h in esc_act["horizonte"]]
    pct_eq = esc_act["frac_eq_dado_t0_pos"].to_numpy() * 100.0
    wape_p = esc_act["WAPE_pers_geral"].to_numpy()

    ax_eq = axs["eq"]
    style_axes(ax_eq, grid_axis="y", hide_all_spines=True)
    bar_cols = [ACCENT if i == 0 else MUTED for i in range(len(x))]
    bars = ax_eq.bar(x, pct_eq, width=0.56, color=bar_cols)
    for b, v, c in zip(bars, pct_eq, bar_cols):
        ax_eq.text(b.get_x() + b.get_width() / 2, v + 3.0, f"{v:.0f}%", ha="center", va="bottom", fontsize=8.6, color=c if c == ACCENT else INK, fontweight="bold")
    ax_eq.set_xticks(x)
    ax_eq.set_xticklabels([])
    ax_eq.set_ylim(0, 108)
    ax_eq.set_yticks([0, 50, 100])
    ax_eq.set_yticklabels(["0%", "50%", "100%"])
    ax_eq.set_title("Repetição exata (t0 > 0)", loc="left", pad=6)

    ax_wp = axs["wape"]
    style_axes(ax_wp, grid_axis="y")
    ax_wp.plot(x, wape_p, color=ACCENT, marker="o", lw=2.0, markersize=5.5)
    for xi, v in zip(x, wape_p):
        ax_wp.annotate(fmt_pt(v, 2), xy=(xi, v), xytext=(0, 7), textcoords="offset points", ha="center", fontsize=8.4, color=ACCENT, fontweight="bold")
    ax_wp.set_xticks(x)
    ax_wp.set_xticklabels(h_labels)
    ax_wp.set_ylim(0, 0.90)
    ax_wp.set_yticks([0.0, 0.4, 0.8])
    ax_wp.set_yticklabels(["0,0", "0,4", "0,8"])
    ax_wp.set_title("WAPE da persistência", loc="left", pad=6)

    save_fig(fig, "fig_02_serie_e_escada")


def fig03_h1_regressao_horizontes() -> None:
    reg = pd.read_csv(R4 / "regressao_horizontes.csv")
    gv = pd.read_csv(R4 / "grafo_difusao_cpu.csv")
    gv_sub = gv[gv["modelo"] == "Graph-VAR (1-hop + 2-hop)"][["horizonte", "modelo", "WAPE", "MAE", "Recall@10"]]
    df = pd.concat([reg[["horizonte", "modelo", "WAPE", "MAE", "Recall@10"]], gv_sub], ignore_index=True)

    series_spec = [
        ("LGBM Residual L1", "Residual L1", ACCENT, "-", 2.4, 5.8, 5, "bold"),
        ("Persistencia", "Persistência", INK, "--", 1.7, 4.4, 4, "bold"),
        ("LGBM L1 (MAE)", "L1", MUTED, "-", 1.3, 3.6, 2, "normal"),
        ("Graph-VAR (1-hop + 2-hop)", "Graph-VAR", MUTED, "-.", 1.2, 3.4, 2, "normal"),
        ("LGBM L2 (bruto)", "L2", LIGHT, ":", 1.4, 3.6, 1, "normal"),
        ("Sazonal historica", "Sazonal", LIGHT, "--", 1.4, 3.4, 1, "normal"),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.25), layout=None)
    fig.subplots_adjust(left=0.058, right=0.885, top=0.81, bottom=0.125, wspace=0.48)
    add_title(fig, "Erro de previsão por horizonte (H1)", left=0.058)

    for ax, col, min_gap, ylim, title in [
        (ax1, "WAPE", 0.056, (0.12, 1.10), "WAPE"),
        (ax2, "Recall@10", 0.019, (0.59, 0.91), "Recall@10"),
    ]:
        style_axes(ax, grid_axis="y")
        end_vals, meta = [], []
        for key, label, color, ls, lw, ms, zo, wt in series_spec:
            s = df[df["modelo"] == key].sort_values("horizonte")
            ax.plot(s["horizonte"], s[col], color=color, ls=ls, marker="o", lw=lw, markersize=ms, zorder=zo)
            end_vals.append(float(s[col].iloc[-1]))
            meta.append((label, color if color not in (MUTED, LIGHT) else GRAY, wt))
        ys = _spread_positions(end_vals, min_gap=min_gap)
        for (label, txt_col, wt), y_pos in zip(meta, ys):
            ax.text(124.0, y_pos, label, color=txt_col, fontsize=8.0, fontweight=wt, va="center", ha="left", clip_on=False)
        ax.set_xlim(24, 122)
        ax.set_ylim(*ylim)
        ax.set_xticks([30, 60, 90, 120])
        ax.set_xticklabels(["t+30", "t+60", "t+90", "t+120"])
        ax.set_title(title, loc="left", pad=8)

    save_fig(fig, "fig_03_h1_regressao_horizontes")


def fig04_h2_eventos_grafo() -> None:
    evt = pd.read_csv(R4 / "eventos_h2.csv")
    imp = pd.read_csv(R4 / "eventos_importancia_grupos.csv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.4, 3.95), gridspec_kw={"width_ratios": [1.18, 1.0]}, layout=None)
    fig.subplots_adjust(left=0.165, right=0.955, top=0.79, bottom=0.135, wspace=0.44)
    add_title(fig, "Efeito dos corredores vizinhos (H2)", left=0.05)

    e120 = evt[evt["horizonte"] == 120]
    rows = [
        ("escalada_1km", "local", "grafo", "Escalada +1 km"),
        ("escalada_1km", "local_sem_cidade", "grafo_sem_cidade", "Escalada (s/ cidade)"),
        ("onset", "local", "grafo", "Onset"),
        ("onset", "local_sem_cidade", "grafo_sem_cidade", "Onset (s/ cidade)"),
    ]
    style_axes(ax1, grid_axis="x", hide_all_spines=True)
    y_pos = np.arange(len(rows))
    for yi, (tarefa, f_loc, f_gra, _) in enumerate(rows):
        v_loc = float(e120[(e120["tarefa"] == tarefa) & (e120["features"] == f_loc)]["PR_AUC"].iloc[0])
        v_gra = float(e120[(e120["tarefa"] == tarefa) & (e120["features"] == f_gra)]["PR_AUC"].iloc[0])
        gain_pct = (v_gra / v_loc - 1.0) * 100.0
        ax1.hlines(yi, v_loc, v_gra, color=ACCENT, lw=2.6, zorder=2)
        ax1.scatter([v_loc], [yi], color=MUTED, s=80, zorder=3)
        ax1.scatter([v_gra], [yi], color=ACCENT, s=85, zorder=4)
        ax1.annotate(f"+{fmt_pt(gain_pct, 1)}%", xy=(v_gra, yi), xytext=(8, 0), textcoords="offset points", ha="left", va="center", fontsize=8.3, color=ACCENT, fontweight="bold")

    ax1.set_yticks(y_pos)
    ax1.set_yticklabels([r[3] for r in rows], fontsize=8.9)
    ax1.set_xlim(0.335, 0.398)
    ax1.set_xticks([0.34, 0.36, 0.38])
    ax1.set_xticklabels(["0,34", "0,36", "0,38"])
    ax1.set_title("PR-AUC t+120: Local (cinza) → +Grafo (coral)", loc="left", pad=10, fontsize=9.5)

    names_grp = {
        "calendar": "Calendário",
        "static": "Estáticas",
        "autoregressive": "Histórico próprio",
        "graph": "Vizinhos (grafo)",
        "inmet": "Chuva (INMET)",
        "cgesp": "Alagamento (CGE)",
        "infosiga": "Sinistros (Infosiga)",
    }
    s = imp[(imp["tarefa"] == "onset") & (imp["horizonte"] == 60)].sort_values("ganho_pct", ascending=True)
    y2 = np.arange(len(s))
    cols2 = [ACCENT if g == "graph" else MUTED for g in s["grupo"]]
    style_axes(ax2, grid_axis="x", hide_all_spines=True)
    bars = ax2.barh(y2, s["ganho_pct"], color=cols2, height=0.56)
    for b, v, g in zip(bars, s["ganho_pct"], s["grupo"]):
        ax2.text(
            v + 0.8,
            b.get_y() + b.get_height() / 2,
            f"{fmt_pt(v, 1)}%",
            va="center",
            fontsize=8.3,
            color=ACCENT if g == "graph" else GRAY,
            fontweight="bold" if g == "graph" else "normal",
        )
    ax2.set_yticks(y2)
    ax2.set_yticklabels([names_grp.get(g, g) for g in s["grupo"]], fontsize=8.8)
    ax2.set_xlim(0, 48)
    ax2.set_title("Importância (Onset t+60)", loc="left", pad=10, fontsize=9.5)

    save_fig(fig, "fig_04_h2_eventos_grafo")


def fig05_h3_cqr_regimes() -> None:
    cqr_anu = pd.read_csv(R4 / "cqr_anual.csv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 3.8), gridspec_kw={"width_ratios": [1.18, 1.0]}, layout=None)
    fig.subplots_adjust(left=0.145, right=0.955, top=0.79, bottom=0.15, wspace=0.32)
    add_title(fig, "Intervalos de 90% em trânsito ativo (H3)", left=0.05)

    def get_val(h: int, reg: str, method: str, col: str) -> float:
        return float(cqr_anu[(cqr_anu["horizonte"] == h) & (cqr_anu["regime"] == reg) & (cqr_anu["metodo"] == method)][col].iloc[0])

    rows = [
        (60, "chuva forte", "t+60 · Chuva forte"),
        (60, "seco", "t+60 · Seco"),
        (30, "chuva forte", "t+30 · Chuva forte"),
        (30, "seco", "t+30 · Seco"),
    ]
    style_axes(ax1, grid_axis="x", hide_all_spines=True)
    ax1.axvspan(88, 92, color=BAND, zorder=0)
    ax1.axvline(90, color=MUTED, ls="--", lw=1.0, zorder=1)

    y_pos = np.arange(len(rows))
    for yi, (h, reg, _) in enumerate(rows):
        cov_b = get_val(h, reg, "Quantis sem calibrar", "cobertura") * 100.0
        cov_m = get_val(h, reg, "CQR Mondrian (seco/chuva)", "cobertura") * 100.0
        if abs(cov_m - cov_b) > 0.1:
            ax1.hlines(yi, cov_b, cov_m, color=LIGHT, lw=2.2, zorder=2)
            ax1.scatter([cov_b], [yi], color=INK, s=75, zorder=3)
            ax1.scatter([cov_m], [yi], color=ACCENT, s=80, zorder=4)
            ax1.annotate(f"{fmt_pt(cov_b, 1)}%", xy=(cov_b, yi), xytext=(-7, 0), textcoords="offset points", ha="right", va="center", fontsize=8.0, color=INK)
            ax1.annotate(f"{fmt_pt(cov_m, 1)}%", xy=(cov_m, yi), xytext=(7, 0), textcoords="offset points", ha="left", va="center", fontsize=8.0, color=ACCENT, fontweight="bold")
        else:
            ax1.scatter([cov_m], [yi], color=ACCENT, s=80, zorder=4)
            ax1.annotate(f"{fmt_pt(cov_m, 1)}%", xy=(cov_m, yi), xytext=(8, 0), textcoords="offset points", ha="left", va="center", fontsize=8.0, color=GRAY)

    ax1.set_yticks(y_pos)
    ax1.set_yticklabels([r[2] for r in rows], fontsize=8.9)
    ax1.set_xlim(86.0, 98.0)
    ax1.set_xticks([88, 90, 92, 95])
    ax1.set_xticklabels(["88%", "90%", "92%", "95%"])
    ax1.set_ylim(-0.55, 3.55)
    ax1.set_title("Cobertura: Bruto (grafite) vs. CQR (coral)", loc="left", pad=10, fontsize=9.4)

    style_axes(ax2, grid_axis="x", hide_all_spines=True)
    h_rows = [(60, "t+60"), (30, "t+30")]
    yh = np.arange(len(h_rows))
    for yi, (h, _) in enumerate(h_rows):
        wd = get_val(h, "seco", "CQR Mondrian (seco/chuva)", "largura_m") / 1000.0
        ww = get_val(h, "chuva forte", "CQR Mondrian (seco/chuva)", "largura_m") / 1000.0
        ax2.hlines(yi, wd, ww, color=ACCENT, lw=2.8, zorder=2)
        ax2.scatter([wd], [yi], color=INK, s=95, zorder=3)
        ax2.scatter([ww], [yi], color=ACCENT, s=100, zorder=4)
        ax2.annotate(f"{fmt_pt(wd, 2)}", xy=(wd, yi), xytext=(-9, 0), textcoords="offset points", ha="right", va="center", fontsize=8.3, color=INK)
        ax2.annotate(f"{fmt_pt(ww, 2)} km", xy=(ww, yi), xytext=(9, 0), textcoords="offset points", ha="left", va="center", fontsize=8.3, color=ACCENT, fontweight="bold")

    ax2.set_yticks(yh)
    ax2.set_yticklabels([r[1] for r in h_rows], fontsize=9.4, fontweight="bold")
    ax2.set_xlim(1.75, 4.45)
    ax2.set_ylim(-0.6, 1.6)
    ax2.set_xticks([2, 3, 4])
    ax2.set_xticklabels(["2 km", "3 km", "4 km"])
    ax2.set_title("Largura: Seco (grafite) → Chuva (coral)", loc="left", pad=10, fontsize=9.4)

    save_fig(fig, "fig_05_h3_cqr_regimes")


def fig06_estudo_choques() -> None:
    ch_par = pd.read_csv(R4 / "choques_alagamento_pareado.csv")
    ch_inf = pd.read_csv(R4 / "choques_infosiga.csv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.1), layout=None)
    fig.subplots_adjust(left=0.065, right=0.895, top=0.805, bottom=0.135, wspace=0.45)
    add_title(fig, "Excesso de lentidão após choques", left=0.065)

    style_axes(ax1, grid_axis="y")
    ax1.axvline(0, color=MUTED, ls=":", lw=1.0, zorder=1)
    ax1.axhline(0, color=LIGHT, lw=0.8, zorder=1)

    end_items = []
    for tipo, col, lab in [("transitavel", INK, "Transitável"), ("intransitavel", ACCENT, "Intransitável")]:
        s = ch_par[ch_par["tipo"] == tipo].sort_values("offset_min")
        t = s["offset_min"].to_numpy()
        yc = s["excesso_corredor_mean"].to_numpy()
        sc = s["excesso_corredor_se"].to_numpy()
        yv = s["excesso_vizinhos_mean"].to_numpy()
        ax1.plot(t, yc, color=col, marker="o", lw=2.1, markersize=4.6, zorder=4)
        ax1.fill_between(t, yc - sc, yc + sc, color=col, alpha=0.10, zorder=2)
        ax1.plot(t, yv, color=col, ls="--", lw=1.25, zorder=3)
        end_items.append((float(yc[-1]), lab, col, "bold"))
        end_items.append((float(yv[-1]), "Vizinhos", col, "normal"))

    ys1 = _spread_positions([e[0] for e in end_items], min_gap=110.0)
    for (_, txt, col, wt), y_pos in zip(end_items, ys1):
        ax1.text(125, y_pos, txt, color=col, fontsize=8.0, fontweight=wt, va="center", ha="left", clip_on=False)

    ax1.set_xticks([-60, -30, 0, 30, 60, 90, 120])
    ax1.set_xlim(-66, 123)
    ax1.set_ylim(-40, 1180)
    ax1.set_ylabel("Metros acima do normal")
    ax1.set_xlabel("Minutos")
    ax1.set_title("Alagamentos (38 corredores)", loc="left", pad=8)

    style_axes(ax2, grid_axis="y")
    ax2.axhline(0, color=LIGHT, ls="--", lw=0.9, zorder=1)
    for grp, col, lab, wt in [
        ("com_vitima", ACCENT, "Com vítima", "bold"),
        ("notificacao_sem_vitima", INK, "Notificação", "normal"),
        ("sem_acidente", MUTED, "Sem acidente", "normal"),
    ]:
        s = ch_inf[ch_inf["grupo"] == grp].sort_values("offset_min")
        t = s["offset_min"].to_numpy()
        ym = s["excesso_mean"].to_numpy()
        ys = s["excesso_se"].to_numpy()
        ax2.plot(t, ym, color=col, marker="o", lw=2.1, markersize=4.6, zorder=4)
        ax2.fill_between(t, ym - ys, ym + ys, color=col, alpha=0.10, zorder=2)
        ax2.text(124, float(ym[-1]), lab, color=col if col != MUTED else GRAY, fontsize=8.0, fontweight=wt, va="center", ha="left", clip_on=False)

    ax2.set_xticks([0, 30, 60, 90, 120])
    ax2.set_xlim(-5, 122)
    ax2.set_ylim(-25, 78)
    ax2.set_xlabel("Minutos após o registro")
    ax2.set_title("Sinistros Infosiga", loc="left", pad=8)

    save_fig(fig, "fig_06_estudo_choques")


def fig07_chuva_faixas_onibus() -> None:
    co = pd.read_csv(R4 / "choques_chuva_onibus.csv")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 3.8), sharey=True, layout=None)
    fig.subplots_adjust(left=0.068, right=0.96, top=0.79, bottom=0.145, wspace=0.10)
    add_title(fig, "Lentidão horária sob chuva forte", left=0.068)

    for ax, bus_flag, title in [
        (ax1, 0, "Sem faixa exclusiva (36)"),
        (ax2, 1, "Com faixa exclusiva (24)"),
    ]:
        style_axes(ax, grid_axis="y")
        dry = co[(co["has_active_bus_corridor"] == bus_flag) & (co["is_heavy_rain"] == 0)].sort_values("hour")
        wet = co[(co["has_active_bus_corridor"] == bus_flag) & (co["is_heavy_rain"] == 1)].sort_values("hour")
        h = dry["hour"].to_numpy()
        yd = dry["densidade_media_m_km"].to_numpy()
        yw = wet["densidade_media_m_km"].to_numpy()

        ax.plot(h, yd, color=INK, ls="--", lw=1.6, zorder=3)
        ax.plot(h, yw, color=ACCENT, lw=2.2, zorder=4)
        ax.fill_between(h, yd, yw, where=(yw >= yd), color=ACCENT, alpha=0.08, interpolate=True, zorder=1)
        ax.text(10.3, float(yw[h == 10][0]) + 4.0, "Chuva forte", color=ACCENT, fontsize=8.1, fontweight="bold", ha="left")
        ax.text(14.5, float(yd[h == 14][0]) - 6.5, "Seco", color=INK, fontsize=8.0, ha="center")
        ax.set_title(title, loc="left", pad=8)
        ax.set_xlabel("Hora")
        ax.set_xticks(range(6, 21, 2))
        ax.set_xlim(5.6, 20.4)
        ax.set_ylim(0, 76)

    ax1.set_ylabel("m por km")
    save_fig(fig, "fig_07_chuva_faixas_onibus")


def fig08_mapa_corredores_sp() -> None:
    gdf = gpd.read_file(GEOM_PATH).to_crs(epsg=31983)
    pan23 = pl.read_parquet(
        PANEL_PATH,
        columns=["corridor_id", "slot_30min", "congestion_t0", "corridor_length_km", "is_weekend", "hour", "meta_is_cet_outage_day"],
    )
    metrics = (
        pan23.filter(
            (pl.col("slot_30min").dt.year() == 2023)
            & (pl.col("meta_is_cet_outage_day") == 0)
            & (pl.col("is_weekend") == 0)
            & (pl.col("hour").is_between(6, 20))
        )
        .group_by("corridor_id")
        .agg(
            (pl.col("congestion_t0") / pl.col("corridor_length_km").clip(lower_bound=0.1))
            .mean()
            .alias("dens_2023_m_km")
        )
        .to_pandas()
    )
    mapped = gdf.merge(metrics, on="corridor_id", how="left", validate="one_to_one")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 5.15), layout=None)
    fig.subplots_adjust(left=0.035, right=0.965, top=0.815, bottom=0.13, wspace=0.05)
    add_title(fig, "Corredores monitorados em São Paulo", left=0.035)

    xmin, ymin, xmax, ymax = mapped.total_bounds
    dx, dy = (xmax - xmin) * 0.06, (ymax - ymin) * 0.06

    vmax = float(np.nanpercentile(mapped["dens_2023_m_km"], 98))
    base_cmap = plt.get_cmap("OrRd")
    cmap = LinearSegmentedColormap.from_list("orrd_min", base_cmap(np.linspace(0.18, 0.96, 256)))
    norm = Normalize(vmin=0, vmax=vmax)

    mapped.sort_values("dens_2023_m_km").plot(column="dens_2023_m_km", cmap=cmap, norm=norm, linewidth=2.2, ax=ax1)
    ax1.set_xlim(xmin - dx, xmax + dx)
    ax1.set_ylim(ymin - dy, ymax + dy)
    ax1.set_axis_off()
    ax1.set_title("Densidade em 2023 (m/km)", loc="left", pad=6)

    cax = fig.add_axes([0.11, 0.085, 0.29, 0.018])
    sm = ScalarMappable(norm=norm, cmap=cmap)
    sm.set_array([])
    cb = fig.colorbar(sm, cax=cax, orientation="horizontal")
    cb.outline.set_visible(False)
    cb.ax.tick_params(length=0, labelsize=7.8, colors=GRAY, pad=3)

    for corr_key, label, text_xy in [
        ("MARGINAL TIETÊ", "Tietê", (xmin + (xmax - xmin) * 0.34, ymax - (ymax - ymin) * 0.12)),
        ("MARGINAL PINHEIROS", "Pinheiros", (xmin + (xmax - xmin) * 0.13, ymin + (ymax - ymin) * 0.34)),
        ("VINTE TRÊS/R BERTA/M GUIMARÃES", "23 de Maio", (xmax - (xmax - xmin) * 0.24, ymin + (ymax - ymin) * 0.22)),
        ("RADIAL LESTE - DEC BR", "Radial Leste", (xmax - (xmax - xmin) * 0.17, ymin + (ymax - ymin) * 0.63)),
    ]:
        sub = mapped[mapped["corredor"] == corr_key]
        if sub.empty:
            continue
        pt = sub.geometry.iloc[0].representative_point()
        ax1.annotate(
            label,
            xy=(pt.x, pt.y),
            xytext=text_xy,
            fontsize=8.0,
            color=INK,
            ha="center",
            va="center",
            arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.75, shrinkA=2, shrinkB=2),
        )

    mapped[~mapped["has_active_bus_corridor"].astype(bool)].plot(ax=ax2, color=MUTED, linewidth=1.55, alpha=0.85, zorder=1)
    mapped[mapped["has_active_bus_corridor"].astype(bool)].plot(ax=ax2, color=ACCENT, linewidth=2.45, alpha=0.96, zorder=2)
    ax2.set_xlim(xmin - dx, xmax + dx)
    ax2.set_ylim(ymin - dy, ymax + dy)
    ax2.set_axis_off()
    ax2.set_title("Faixas exclusivas: 24 com (coral) · 36 sem (cinza)", loc="left", pad=6, fontsize=9.5)

    save_fig(fig, "fig_08_mapa_corredores_sp")


def fig09_piloto_pesquisa() -> None:
    hl = pd.read_csv(R4 / "piloto_meia_vida_choques.csv")
    dv = pd.read_csv(R4 / "piloto_deriva_pesos.csv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.9, 4.15), layout=None)
    fig.subplots_adjust(left=0.068, right=0.895, top=0.805, bottom=0.145, wspace=0.45)
    add_title(fig, "Piloto: desvio de fila, meia-vida e deriva temporal", left=0.068)

    style_axes(ax1, grid_axis="y")
    ax1.axvline(0, color=MUTED, ls=":", lw=1.0, zorder=1)
    ax1.axhline(0, color=LIGHT, lw=0.8, zorder=1)
    ends = []
    for key, col, lab in [("alagamento_transitavel", INK, "Transitável"), ("alagamento_intransitavel", ACCENT, "Intransitável")]:
        s = hl[hl["choque"] == key].sort_values("offset_min")
        t = s["offset_min"].to_numpy()
        ec = s["excesso_mean"].to_numpy()
        ev = s["excesso_viz_mean"].to_numpy()
        dc = ec - ec[0]
        dvz = ev - ev[0]
        ax1.plot(t, dc, color=col, marker="o", lw=2.1, markersize=4.4, zorder=4)
        ax1.plot(t, dvz, color=col, ls="--", lw=1.35, zorder=3)
        ends.append((float(dc[-1]), lab, col, "bold"))
        ends.append((float(dvz[-1]), "Vizinhos", col, "normal"))

    ys = _spread_positions([e[0] for e in ends], min_gap=65.0)
    for (_, txt, col, wt), y_pos in zip(ends, ys):
        ax1.text(246, y_pos, txt, color=col, fontsize=7.9, fontweight=wt, va="center", ha="left", clip_on=False)

    ax1.set_xticks([-60, 0, 60, 120, 180, 240])
    ax1.set_xlim(-68, 244)
    ax1.set_ylim(-140, 595)
    ax1.set_xlabel("Minutos")
    ax1.set_ylabel("Δ metros vs. −60 min")
    ax1.set_title("Salto e recuperação (38 corredores)", loc="left", pad=8)

    style_axes(ax2, grid_axis="y")
    pers = {30: 0.2019, 60: 0.3862, 90: 0.5533, 120: 0.7080}
    for peso, col, ls, lab, wt in [
        ("uniforme", MUTED, "--", "Uniforme", "normal"),
        ("decaimento_2a", INK, "-", "Meia-vida 2a", "normal"),
        ("decaimento_1a", ACCENT, "-", "Meia-vida 1a", "bold"),
    ]:
        s = dv[dv["peso"] == peso].sort_values("horizonte")
        hs = s["horizonte"].to_numpy()
        rel = np.array([(w / pers[int(h)] - 1.0) * 100.0 for h, w in zip(hs, s["WAPE"])])
        ax2.plot(hs, rel, color=col, ls=ls, marker="o", lw=2.2 if peso == "decaimento_1a" else 1.5, markersize=4.8)
        y_end = float(rel[-1])
        if peso == "decaimento_2a":
            y_end += 0.12
        elif peso == "decaimento_1a":
            y_end -= 0.12
        ax2.text(124, y_end, lab, color=col if col != MUTED else GRAY, fontsize=8.0, fontweight=wt, va="center", ha="left", clip_on=False)

    ax2.axhline(0, color=LIGHT, ls=":", lw=1.0, zorder=1)
    ax2.text(30, 0.35, "Persistência (0%)", fontsize=7.6, color=GRAY, ha="left", va="bottom")
    ax2.set_xticks([30, 60, 90, 120])
    ax2.set_xticklabels(["t+30", "t+60", "t+90", "t+120"])
    ax2.set_xlim(24, 122)
    ax2.set_ylim(-15.0, 2.0)
    ax2.set_ylabel("Δ WAPE vs. persistência (%)")
    ax2.set_title("Pesos temporais (LGBM Residual L1)", loc="left", pad=8)

    save_fig(fig, "fig_09_piloto_pesquisa")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fig02_serie_e_escada()
    fig03_h1_regressao_horizontes()
    fig04_h2_eventos_grafo()
    fig05_h3_cqr_regimes()
    fig06_estudo_choques()
    fig07_chuva_faixas_onibus()
    fig08_mapa_corredores_sp()
    fig09_piloto_pesquisa()
    print(f"\nTodas as 8 figuras data-driven minimalistas geradas em {OUT}")


if __name__ == "__main__":
    main()
