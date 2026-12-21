"""Constrói o painel horário (30 min) causal de treinamento do FluxoSP (2019–2023).

Combina:
1. CET Lentidão por Trechos (60 corredores × 87.648 slots = 5.258.880 linhas)
2. Topologia do grafo de corredores (`corridor_mapping.parquet`, `corridor_adjacency.parquet`)
3. Infosiga-SP (sinistros com vítima vs notificações; `hora_ausente` e `NaT` excluídos)
4. INMET SP Capital (`A701`, `A771`, com warm-up em 2018-12-31 e fallback entre estações)
5. CGE-SP alagamentos históricos (2019–2023; estritamente causal `ts_inicio <= t <= ts_fim`)
6. Atributos estáticos de corredor e calendário/feriados de São Paulo

Guardrails de não-vazamento:
- NUNCA lê ou referencia `pontos_alagamento.geojson` (2026).
- Exporta contrato explícito de esquema (`KEY_COLS`, `TARGET_COLS`, `METADATA_COLS`,
  `FEATURE_COLS`) e salva `fluxosp_training_schema.json`.
- `meta_is_cet_outage_day` é estritamente diagnóstico (`METADATA_COLS`) e nunca entra
  em `FEATURE_COLS` nem no cálculo de nenhuma feature.
- Alvos (`target_t30`, `target_t60`) são criados via `shift(-1)` / `shift(-2)` por
  `corridor_id`, preservando `NaN` no final da série (sem zero-fill).
"""

from __future__ import annotations

import datetime as dt
import json
import logging
import re
import unicodedata
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

LOGGER = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

CET_PATH = PROCESSED_DIR / "cet_lentidao_trechos_sp.parquet"
CORRIDOR_MAPPING_PATH = PROCESSED_DIR / "corridor_mapping.parquet"
CORRIDOR_ADJ_PATH = PROCESSED_DIR / "corridor_adjacency.parquet"
INFOSIGA_PATH = PROCESSED_DIR / "infosiga_sinistros_sp.parquet"
INMET_PATH = PROCESSED_DIR / "inmet_sp_capital.parquet"
CGESP_PATH = PROCESSED_DIR / "cgesp_alagamentos_sp.parquet"

OUTPUT_PANEL_PATH = PROCESSED_DIR / "fluxosp_training_panel.parquet"
OUTPUT_SCHEMA_PATH = PROCESSED_DIR / "fluxosp_training_schema.json"

# ---------------------------------------------------------------------------
# Schema Contract (exported for Step 3 models)
# ---------------------------------------------------------------------------
KEY_COLS: list[str] = [
    "corridor_id",
    "slot_30min",
]

TARGET_COLS: list[str] = [
    "target_t30",
    "target_t60",
]

METADATA_COLS: list[str] = [
    "meta_is_cet_outage_day",
]

AUTOREGRESSIVE_COLS: list[str] = [
    "congestion_t0",
    "expressa_t0",
    "n_trechos_t0",
    "congestion_lag_30m",
    "congestion_lag_60m",
    "congestion_lag_90m",
    "congestion_lag_120m",
    "congestion_lag_150m",
    "congestion_lag_180m",
    "congestion_lag_24h",
    "congestion_lag_7d",
    "congestion_roll_mean_2h",
    "congestion_roll_max_2h",
    "congestion_roll_mean_3h",
    "congestion_roll_std_3h",
    "congestion_diff_30m",
    "congestion_diff_60m",
    "city_congestion_t0",
    "city_congestion_lag_30m",
]

GRAPH_COLS: list[str] = [
    "nbr_congestion_wmean_t0",
    "nbr_congestion_wmean_lag_30m",
    "nbr_congestion_max_t0",
    "opp_dir_congestion_t0",
]

INFOSIGA_COLS: list[str] = [
    "infosiga_victim_1h",
    "infosiga_victim_3h",
    "infosiga_notificacao_1h",
    "infosiga_notificacao_3h",
    "infosiga_severe_3h",
    "infosiga_city_victim_1h",
    "infosiga_city_notificacao_1h",
]

INMET_COLS: list[str] = [
    "rain_1h",
    "rain_3h",
    "rain_6h",
    "rain_1h_city_max",
    "rain_3h_city_max",
    "rain_6h_city_max",
    "rain_1h_city_mean",
    "is_heavy_rain",
    "temp_c",
    "umidade_pct",
    "vento_ms",
]

CGESP_COLS: list[str] = [
    "cge_city_active_total",
    "cge_city_active_intransitavel",
    "cge_city_max_elapsed_min",
    "cge_zone_active_total",
    "cge_corridor_active_count",
    "cge_corridor_active_intransitavel",
]

STATIC_COLS: list[str] = [
    "has_active_bus_corridor",
    "corridor_length_km",
    "corridor_rank_pre2023",
    "regiao_code",
]

CALENDAR_COLS: list[str] = [
    "hour",
    "minute",
    "slot_of_day",
    "dow",
    "month",
    "year",
    "is_weekend",
    "is_holiday_sp",
    "is_covid_period",
    "hour_sin",
    "hour_cos",
    "dow_sin",
    "dow_cos",
]

FEATURE_COLS: list[str] = (
    AUTOREGRESSIVE_COLS
    + GRAPH_COLS
    + INFOSIGA_COLS
    + INMET_COLS
    + CGESP_COLS
    + STATIC_COLS
    + CALENDAR_COLS
)

HEAVY_RAIN_RULE = "(rain_1h_city_max >= 5.0) | (rain_3h_city_max >= 10.0)"

PANEL_START = pd.Timestamp("2019-01-01 00:00:00")
PANEL_END = pd.Timestamp("2023-12-31 23:30:00")
WARMUP_INFOSIGA_START = pd.Timestamp("2018-12-31 18:00:00")
WARMUP_INMET_START = pd.Timestamp("2018-12-31 12:00:00")

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _normalize_text(value: Any) -> str:
    """Remove acentos, parênteses e pontuação; retorna texto em MAIÚSCULAS."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return ""
    text = str(value)
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode("ascii")
    text = re.sub(r"\([^)]*\)", " ", text)
    text = re.sub(r"[^A-Za-z0-9]+", " ", text)
    return re.sub(r"\s+", " ", text).strip().upper()


def _easter_date(year: int) -> dt.date:
    """Algoritmo gregoriano (Meeus/Jones/Butcher) para domingo de Páscoa."""
    a = year % 19
    b = year // 100
    c = year % 100
    d = b // 4
    e = b % 4
    f = (b + 8) // 25
    g = (b - f + 1) // 3
    h = (19 * a + b - d - g + 15) % 30
    i = c // 4
    k = c % 4
    l_val = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 22 * l_val) // 451
    month = (h + l_val - 7 * m + 114) // 31
    day = ((h + l_val - 7 * m + 114) % 31) + 1
    return dt.date(year, month, day)


def _sp_holidays_set(years: list[int]) -> set[dt.date]:
    """Feriados nacionais, estaduais (SP) e municipais (São Paulo) para os anos dados."""
    fixed_mmdd = [
        (1, 1),   # Confraternização Universal
        (1, 25),  # Aniversário de São Paulo
        (4, 21),  # Tiradentes
        (5, 1),   # Dia do Trabalho
        (7, 9),   # Revolução Constitucionalista (SP)
        (9, 7),   # Independência do Brasil
        (10, 12), # Nossa Senhora Aparecida
        (11, 2),  # Finados
        (11, 15), # Proclamação da República
        (11, 20), # Consciência Negra (SP capital)
        (12, 25), # Natal
    ]
    holidays: set[dt.date] = set()
    for y in years:
        for m, d in fixed_mmdd:
            holidays.add(dt.date(y, m, d))
        easter = _easter_date(y)
        holidays.add(easter - dt.timedelta(days=48))  # Segunda de Carnaval
        holidays.add(easter - dt.timedelta(days=47))  # Terça de Carnaval
        holidays.add(easter - dt.timedelta(days=2))   # Sexta-Feira Santa
        holidays.add(easter + dt.timedelta(days=60))  # Corpus Christi
    return holidays


def _build_corridor_cge_phrases(corridor_mapping: pd.DataFrame) -> dict[str, list[str]]:
    """Constrói lista de frases canônicas multi-palavra / não-ambíguas por corredor."""
    # Prefixos de logradouro removidos para gerar frases-núcleo canônicas
    type_prefix_re = re.compile(
        r"^(AV|AVENIDA|R|RUA|PTE|PONTE|VD|VIADUTO|TN|TUNEL|CV|COMPLEXO VIARIO|"
        r"ES|EST|ESTRADA|VIA|AC|ACESSO|ALC|ALCA|MARGINAL|PROF|DR|ENG|PRES|GAL|DEP|"
        r"JORN|MAJ|MJ|CD|CDSSA|EMB|MAR)\s+"
    )

    def strip_prefixes(s: str) -> str:
        prev = None
        cur = s.strip()
        while prev != cur:
            prev = cur
            cur = type_prefix_re.sub("", cur).strip()
        return cur

    # Aliases extras de alta precisão (formas abreviadas/alternativas usadas pelo CGE-SP)
    manual_aliases: dict[str, list[str]] = {
        "MARGINAL TIETE": [
            "MARGINAL TIETE",
            "OTAVIANO ALVES DE LIMA",
            "MORVAN DIAS DE FIGUEIREDO",
            "ASSIS CHATEAUBRIAND",
            "ELISABETH DE ROBIANO",
            "MACEDO SOARES",
            "EMBAIXADOR MACEDO SOARES",
            "PRESIDENTE CASTELO BRANCO",
            "CASTELO BRANCO",
            "GUILHERME COTCHING",
            "ZAKI NARCHI",
        ],
        "MARGINAL PINHEIROS": [
            "MARGINAL PINHEIROS",
            "NACOES UNIDAS",
            "MAGALHAES DE CASTRO",
            "ENG BILLINGS",
            "ENGENHEIRO BILLINGS",
        ],
        "VINTE TRES/R BERTA/M GUIMARAES": [
            "VINTE E TRES DE MAIO",
            "23 DE MAIO",
            "RUBEM BERTA",
            "MOREIRA GUIMARAES",
        ],
        "VALE/P MAIA/TIRAD/S DUMONT": [
            "PRESTES MAIA",
            "TIRADENTES",
            "SANTOS DUMONT",
            "VALE DO ANHANGABAU",
            "ANHANGABAU",
        ],
        "RADIAL LESTE": [
            "RADIAL LESTE",
            "ALCANTARA MACHADO",
            "CD DE FRONTIN",
            "CONDE DE FRONTIN",
        ],
        "LIGACAO LESTE OESTE": [
            "RADIAL LESTE OESTE",
            "AMARAL GURGEL",
            "DONA PAULINA",
            "LIGACAO LESTE OESTE",
        ],
        "ESTADO, AV DO": ["AV DO ESTADO", "DO ESTADO"],
        "BANDEIRANTES, AV DOS": ["DOS BANDEIRANTES", "AV BANDEIRANTES"],
        "SALIM FARAH MALUF": ["SALIM FARAH MALUF", "PTE DO TATUAPE", "PONTE DO TATUAPE"],
        "REBOUCAS": ["AV REBOUCAS", "EUSEBIO MATOSO"],
        "WASHINGTON LUIS": ["WASHINGTON LUIS"],
        "ARICANDUVA": ["ARICANDUVA"],
        "INTERLAGOS": ["AV INTERLAGOS"],
        "PAULISTA": ["AV PAULISTA"],
        "ANHAIA MELLO": ["ANHAIA MELLO"],
        "FRANCISCO MORATO": ["FRANCISCO MORATO"],
        "JUSCELINO KUBITSCHEK": ["JUSCELINO KUBITSCHEK"],
        "ATLANTICA": ["AV ATLANTICA"],
        "ATILIO FONTANA": ["ATILIO FONTANA"],
        "FERNANDO VIEIRA DE MELLO": ["FERNANDO VIEIRA DE MELLO"],
        "RAPOSO TAVARES": ["RAPOSO TAVARES"],
        "ITAPECERICA": ["ITAPECERICA"],
        "JOAO DIAS": ["JOAO DIAS"],
        "CRUZEIRO DO SUL": ["CRUZEIRO DO SUL"],
        "GUARAPIRANGA": ["AV GUARAPIRANGA", "GUARAPIRANGA"],
        "NOVE DE JULHO": ["NOVE DE JULHO", "9 DE JULHO"],
        "PACAEMBU": ["PACAEMBU", "ABRAAO RIBEIRO", "MAJ NATANAEL", "MAJOR NATANAEL"],
        "ORDEM E PROGRESSO": ["ORDEM E PROGRESSO", "PONTE DO LIMAO", "PTE DO LIMAO"],
        "MORUMBI": ["AV MORUMBI", "PONTE DO MORUMBI", "PTE MORUMBI", "PONTE MORUMBI"],
        "CARLOS CALDEIRA FILHO": ["CARLOS CALDEIRA FILHO"],
        "CIDADE JARDIM": ["CIDADE JARDIM", "AV EUROPA", "R COLOMBIA", "RUA COLOMBIA"],
        "FRANCISCO MATARAZZO": ["FRANCISCO MATARAZZO"],
        "ARY TORRES": ["ARY TORRES"],
        "EDGAR FACO": ["EDGAR FACO"],
        "GUIDO CALOI": ["GUIDO CALOI"],
        "AYRTON SENNA": ["AYRTON SENNA"],
        "TRIB DE JUSTICA": ["TRIBUNAL DE JUSTICA"],
        "MAX FEFFER": ["MAX FEFFER"],
        "REPUBLICA DA ARMENIA": ["REPUBLICA DA ARMENIA"],
    }

    # Nunca aceitar palavras genéricas isoladas
    forbidden_singles = {
        "BRANCO", "SANTOS", "PAULO", "ESTADO", "SUL", "NORTE", "LESTE", "OESTE",
        "CENTRO", "BAIRRO", "MARGINAL", "PONTE", "TUNEL", "VIADUTO", "AVENIDA",
        "RUA", "ESTRADA", "MAIO", "JULHO", "FILHO", "TORRES", "UNIDAS", "NACOES",
        "DE", "DO", "DA", "DOS", "DAS", "E", "NO", "NA", "NOVO", "NOVA", "SAO",
    }

    phrases_by_corridor: dict[str, list[str]] = {}
    for _, row in corridor_mapping.iterrows():
        cid = str(row["corridor_id"])
        corredor_norm = _normalize_text(row["corredor"])
        candidates: set[str] = set()

        # 1) A partir de matched_geosampa_names
        geo_names = row["matched_geosampa_names"]
        if isinstance(geo_names, (list, np.ndarray)):
            for gname in geo_names:
                gnorm = _normalize_text(gname)
                if not gnorm:
                    continue
                core = strip_prefixes(gnorm)
                if len(core) >= 8 and (" " in core or core not in forbidden_singles):
                    # Se tiver apenas 1 palavra muito comum, prefere a forma com prefixo
                    if " " not in core and core in {"ESTADO", "BRANCO", "EUROPA", "COLOMBIA", "PAULISTA", "INTERLAGOS", "ATLANTICA", "MORUMBI", "BANDEIRANTES"}:
                        candidates.add(gnorm)
                    else:
                        candidates.add(core)

        # 2) Aliases manuais de alta precisão
        for key, alias_list in manual_aliases.items():
            if key in corredor_norm:
                for alias in alias_list:
                    anorm = _normalize_text(alias)
                    if anorm and anorm not in forbidden_singles and len(anorm) >= 7:
                        candidates.add(anorm)

        # Remover substrings redundantes que sejam apenas 1 palavra proibida
        cleaned = sorted(
            p for p in candidates
            if p not in forbidden_singles and len(p) >= 7
        )
        phrases_by_corridor[cid] = cleaned

    return phrases_by_corridor


# ---------------------------------------------------------------------------
# Feature Builders
# ---------------------------------------------------------------------------


def _compute_cet_features(cet_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Calcula alvos, lags autorregressivos, rolling stats, deltas, total cidade e outage flag."""
    LOGGER.info("Processando features autorregressivas e alvos CET...")
    df = cet_df.sort_values(["corridor_id", "slot_30min"], kind="mergesort").reset_index(drop=True)

    # Verificação de grade densa e ordenada
    n_corridors = df["corridor_id"].nunique()
    expected_slots = 87_648
    if len(df) != n_corridors * expected_slots:
        raise ValueError(
            f"Painel CET inesperado: {len(df)} linhas (esperado {n_corridors} × {expected_slots})"
        )

    out = pd.DataFrame(
        {
            "corridor_id": df["corridor_id"].astype("category"),
            "slot_30min": df["slot_30min"].astype("datetime64[us]"),
        }
    )

    ext = df["extensao_m"].astype("float32")
    out["congestion_t0"] = ext
    out["expressa_t0"] = df["extensao_expressa_m"].astype("float32")
    out["n_trechos_t0"] = df["n_trechos_ativos"].astype("int16")

    # Alvos futuros (NÃO preencher NaNs do final da série!)
    grp_ext = ext.groupby(out["corridor_id"], observed=True)
    out["target_t30"] = grp_ext.shift(-1).astype("float32")
    out["target_t60"] = grp_ext.shift(-2).astype("float32")

    # Lags estritamente passados
    lag_specs = [
        ("congestion_lag_30m", 1),
        ("congestion_lag_60m", 2),
        ("congestion_lag_90m", 3),
        ("congestion_lag_120m", 4),
        ("congestion_lag_150m", 5),
        ("congestion_lag_180m", 6),
        ("congestion_lag_24h", 48),
        ("congestion_lag_7d", 336),
    ]
    for col_name, k in lag_specs:
        out[col_name] = grp_ext.shift(k).astype("float32")

    # Rolling summaries estritamente causais [t-w+1 .. t]
    out["congestion_roll_mean_2h"] = (
        grp_ext.rolling(4, min_periods=1).mean().reset_index(level=0, drop=True).astype("float32")
    )
    out["congestion_roll_max_2h"] = (
        grp_ext.rolling(4, min_periods=1).max().reset_index(level=0, drop=True).astype("float32")
    )
    out["congestion_roll_mean_3h"] = (
        grp_ext.rolling(6, min_periods=1).mean().reset_index(level=0, drop=True).astype("float32")
    )
    out["congestion_roll_std_3h"] = (
        grp_ext.rolling(6, min_periods=1).std().reset_index(level=0, drop=True).astype("float32")
    )

    # Deltas / momentum
    out["congestion_diff_30m"] = (out["congestion_t0"] - out["congestion_lag_30m"]).astype("float32")
    out["congestion_diff_60m"] = (out["congestion_t0"] - out["congestion_lag_60m"]).astype("float32")

    # Matriz densa (T, N) para agregados city-wide e grafo
    pivot_m = (
        df.pivot(index="slot_30min", columns="corridor_id", values="extensao_m")
        .sort_index()
        .astype("float32")
    )
    city_sum = pivot_m.sum(axis=1).astype("float32")
    city_df = pd.DataFrame(
        {
            "slot_30min": city_sum.index,
            "city_congestion_t0": city_sum.to_numpy(dtype=np.float32),
            "city_congestion_lag_30m": city_sum.shift(1).to_numpy(dtype=np.float32),
        }
    )

    # Diagnóstico NÃO-CAUSAL de outage day (dias úteis 08:00–19:00 com soma == 0.0m)
    # Estritamente em METADATA_COLS, NUNCA em FEATURE_COLS!
    is_weekday = city_df["slot_30min"].dt.day_of_week < 5
    in_daytime = city_df["slot_30min"].dt.hour.between(8, 19)
    day_totals = (
        city_df.loc[is_weekday & in_daytime]
        .groupby(city_df["slot_30min"].dt.date)["city_congestion_t0"]
        .sum()
    )
    outage_dates = set(day_totals.index[day_totals == 0.0])
    LOGGER.info("Dias úteis com outage CET (08:00–19:00 == 0m): %d", len(outage_dates))
    city_df["meta_is_cet_outage_day"] = city_df["slot_30min"].dt.date.isin(outage_dates)

    out = out.merge(city_df, on="slot_30min", how="left")
    return out, pivot_m


def _compute_graph_features(
    pivot_m: pd.DataFrame,
    adj_df: pd.DataFrame,
) -> pd.DataFrame:
    """Calcula features espaciais de vizinhos no grafo via multiplicação matricial vetorizada."""
    LOGGER.info("Calculando features de vizinhos do grafo (%d arestas)...", len(adj_df))
    corridors = list(pivot_m.columns)
    c_to_idx = {str(c): i for i, c in enumerate(corridors)}
    n_c = len(corridors)
    n_t = len(pivot_m)

    mat = pivot_m.to_numpy(dtype=np.float32)  # (T, N)

    w_transfer = np.zeros((n_c, n_c), dtype=np.float32)
    mask_transfer = np.zeros((n_c, n_c), dtype=bool)
    w_opp = np.zeros((n_c, n_c), dtype=np.float32)

    for _, r in adj_df.iterrows():
        src = str(r["src_corridor_id"])
        dst = str(r["dst_corridor_id"])
        if src not in c_to_idx or dst not in c_to_idx:
            continue
        si, di = c_to_idx[src], c_to_idx[dst]
        etype = str(r["edge_type"])
        wnorm = float(r["weight_norm"])
        if etype == "spatial_transfer":
            w_transfer[si, di] += wnorm
            mask_transfer[si, di] = True
        elif etype == "same_corridor_opposite_dir":
            w_opp[si, di] += wnorm

    # Weighted mean dos vizinhos spatial_transfer em t (para cada dst = soma_src M[t, src] * W[src, dst])
    nbr_wmean = mat @ w_transfer  # (T, N)
    nbr_wmean_lag1 = np.vstack([np.full((1, n_c), np.nan, dtype=np.float32), nbr_wmean[:-1, :]])

    # Max dos vizinhos spatial_transfer em t (0.0 se corredor não tiver vizinhos entrantes)
    nbr_max = np.zeros((n_t, n_c), dtype=np.float32)
    for di in range(n_c):
        src_indices = np.where(mask_transfer[:, di])[0]
        if src_indices.size > 0:
            nbr_max[:, di] = mat[:, src_indices].max(axis=1)

    # Sentido oposto do mesmo corredor em t
    opp_dir = mat @ w_opp  # (T, N)

    # Empacota em long format na mesma ordem (corridor_id, slot_30min) de out
    # IMPORTANTE: pivot_m tem shape (T, N) -> transpor para (N, T) e achatar em C-order
    # garante ordem exata (corridor 0: t=0..T-1, corridor 1: t=0..T-1, ...).
    slots = pivot_m.index.to_numpy()
    graph_df = pd.DataFrame(
        {
            "corridor_id": pd.Categorical(
                np.repeat(corridors, n_t), categories=corridors
            ),
            "slot_30min": np.tile(slots, n_c),
            "nbr_congestion_wmean_t0": nbr_wmean.T.ravel(),
            "nbr_congestion_wmean_lag_30m": nbr_wmean_lag1.T.ravel(),
            "nbr_congestion_max_t0": nbr_max.T.ravel(),
            "opp_dir_congestion_t0": opp_dir.T.ravel(),
        }
    )
    return graph_df


def _compute_infosiga_features(
    corridor_mapping: pd.DataFrame,
    slots: pd.DatetimeIndex,
) -> pd.DataFrame:
    """Agrega sinistros Infosiga-SP em janelas estritamente passadas `(t - W, t]`."""
    LOGGER.info("Processando choques Infosiga-SP (estritamente causal)...")
    inf = pd.read_parquet(
        INFOSIGA_PATH,
        columns=[
            "id_sinistro",
            "ano_sinistro",
            "hora_ausente",
            "is_notificacao",
            "timestamp_sinistro",
            "h3_res8",
            "qtd_gravidade_fatal",
            "qtd_gravidade_grave",
        ],
    )

    m_19_23 = inf["ano_sinistro"].between(2019, 2023)
    dropped_19_23 = int((m_19_23 & (inf["hora_ausente"] | inf["timestamp_sinistro"].isna())).sum())
    LOGGER.info("Infosiga 2019–2023 descartados por hora_ausente/NaT: %d", dropped_19_23)

    valid = inf.loc[
        inf["timestamp_sinistro"].notna()
        & (~inf["hora_ausente"].astype(bool))
        & (inf["timestamp_sinistro"] >= WARMUP_INFOSIGA_START)
        & (inf["timestamp_sinistro"] <= PANEL_END)
    ].copy()

    # Garante precisão datetime64[us] e mapeamento CAUSAL via ceil("30min"):
    # - 14:00:00 -> 14:00:00 (entra em (13:30, 14:00])
    # - 14:01:00 -> 14:30:00 (NÃO entra em t=14:00; entra apenas a partir de t=14:30)
    valid["obs_slot"] = valid["timestamp_sinistro"].dt.ceil("30min").astype("datetime64[us]")
    valid["is_victim"] = (~valid["is_notificacao"].astype(bool)).astype(np.int8)
    valid["is_notif"] = valid["is_notificacao"].astype(bool).astype(np.int8)
    valid["is_severe"] = (
        (valid["is_victim"] == 1)
        & ((valid["qtd_gravidade_fatal"] > 0) | (valid["qtd_gravidade_grave"] > 0))
    ).astype(np.int8)

    LOGGER.info(
        "Infosiga válidos (warm-up + 2019–2023): %d (victim=%d, notificacao=%d, severe=%d)",
        len(valid),
        int(valid["is_victim"].sum()),
        int(valid["is_notif"].sum()),
        int(valid["is_severe"].sum()),
    )

    # Grade estendida com warm-up para rolling causal preciso em 2019-01-01 00:00..02:30
    full_slots = pd.date_range(WARMUP_INFOSIGA_START, PANEL_END, freq="30min")
    slot_to_pos = {ts: i for i, ts in enumerate(full_slots)}
    n_full = len(full_slots)
    panel_start_idx = slot_to_pos[PANEL_START]

    # City-wide
    city_victim_bin = np.zeros(n_full, dtype=np.int16)
    city_notif_bin = np.zeros(n_full, dtype=np.int16)
    city_grp = valid.groupby("obs_slot")[["is_victim", "is_notif"]].sum()
    city_idx = np.array([slot_to_pos[ts] for ts in city_grp.index if ts in slot_to_pos], dtype=np.int32)
    valid_city_mask = [ts in slot_to_pos for ts in city_grp.index]
    city_victim_bin[city_idx] = city_grp.loc[valid_city_mask, "is_victim"].to_numpy(dtype=np.int16)
    city_notif_bin[city_idx] = city_grp.loc[valid_city_mask, "is_notif"].to_numpy(dtype=np.int16)

    city_victim_1h = (
        pd.Series(city_victim_bin).rolling(2, min_periods=1).sum().to_numpy(dtype=np.int16)[panel_start_idx:]
    )
    city_notif_1h = (
        pd.Series(city_notif_bin).rolling(2, min_periods=1).sum().to_numpy(dtype=np.int16)[panel_start_idx:]
    )

    # Match espacial por H3 res-8 ring-1 com deduplicação (corridor_id, id_sinistro)
    map_rows: list[tuple[str, str]] = []
    for _, r in corridor_mapping.iterrows():
        cid = str(r["corridor_id"])
        cells = r["h3_res8_ring1_cells"]
        if isinstance(cells, (list, np.ndarray)):
            for cell in cells:
                map_rows.append((str(cell), cid))
    h3_to_corridor = pd.DataFrame(map_rows, columns=["h3_res8", "corridor_id"]).drop_duplicates()

    joined = valid[["id_sinistro", "obs_slot", "h3_res8", "is_victim", "is_notif", "is_severe"]].merge(
        h3_to_corridor, on="h3_res8", how="inner"
    )
    joined = joined.drop_duplicates(subset=["corridor_id", "id_sinistro"])

    agg = joined.groupby(["corridor_id", "obs_slot"], as_index=False)[
        ["is_victim", "is_notif", "is_severe"]
    ].sum()

    corridors = corridor_mapping["corridor_id"].astype(str).tolist()
    c_to_idx = {c: i for i, c in enumerate(corridors)}
    n_c = len(corridors)
    n_t = len(slots)

    vic_bin = np.zeros((n_c, n_full), dtype=np.int16)
    not_bin = np.zeros((n_c, n_full), dtype=np.int16)
    sev_bin = np.zeros((n_c, n_full), dtype=np.int16)

    for r in agg.itertuples(index=False):
        ci = c_to_idx.get(str(r.corridor_id))
        ti = slot_to_pos.get(r.obs_slot)
        if ci is not None and ti is not None:
            vic_bin[ci, ti] = r.is_victim
            not_bin[ci, ti] = r.is_notif
            sev_bin[ci, ti] = r.is_severe

    # Rolling sums causais vetorizados via cumsum ao longo do eixo tempo
    def _roll_sum_slice(arr: np.ndarray, window: int) -> np.ndarray:
        cs = np.cumsum(arr, axis=1, dtype=np.int32)
        res = cs.copy()
        res[:, window:] = cs[:, window:] - cs[:, :-window]
        return res[:, panel_start_idx:].astype(np.int16)

    vic_1h = _roll_sum_slice(vic_bin, 2)
    vic_3h = _roll_sum_slice(vic_bin, 6)
    not_1h = _roll_sum_slice(not_bin, 2)
    not_3h = _roll_sum_slice(not_bin, 6)
    sev_3h = _roll_sum_slice(sev_bin, 6)

    out = pd.DataFrame(
        {
            "corridor_id": pd.Categorical(np.repeat(corridors, n_t), categories=corridors),
            "slot_30min": np.tile(slots.to_numpy(), n_c),
            "infosiga_victim_1h": vic_1h.ravel(),
            "infosiga_victim_3h": vic_3h.ravel(),
            "infosiga_notificacao_1h": not_1h.ravel(),
            "infosiga_notificacao_3h": not_3h.ravel(),
            "infosiga_severe_3h": sev_3h.ravel(),
            "infosiga_city_victim_1h": np.tile(city_victim_1h, n_c),
            "infosiga_city_notificacao_1h": np.tile(city_notif_1h, n_c),
        }
    )
    return out


def _compute_inmet_features(
    corridor_mapping: pd.DataFrame,
    slots: pd.DatetimeIndex,
) -> pd.DataFrame:
    """Processa precipitação e variáveis meteorológicas INMET com fallback entre estações."""
    LOGGER.info("Processando dados meteorológicos INMET (A701 / A771)...")
    inm = pd.read_parquet(
        INMET_PATH,
        columns=[
            "timestamp_sp",
            "station_code",
            "precipitacao_mm",
            "temp_bulbo_seco_c",
            "umidade_rel_pct",
            "vento_velocidade_ms",
        ],
    )
    inm = inm.loc[
        (inm["timestamp_sp"] >= WARMUP_INMET_START)
        & (inm["timestamp_sp"] <= pd.Timestamp("2023-12-31 23:00:00"))
    ].copy()

    n_dups = int(inm.duplicated(subset=["station_code", "timestamp_sp"]).sum())
    if n_dups > 0:
        raise ValueError(f"INMET possui {n_dups} duplicatas em (station_code, timestamp_sp)!")

    # Reindexa em grade horária densa por estação para rolling exato
    hourly_idx = pd.date_range(WARMUP_INMET_START, "2023-12-31 23:00:00", freq="h")
    station_frames: dict[str, pd.DataFrame] = {}
    for st in ("A701", "A771"):
        sub = (
            inm.loc[inm["station_code"] == st]
            .set_index("timestamp_sp")
            .reindex(hourly_idx)
        )
        station_frames[st] = sub

    # Fallback cruzado entre estações antes de rolling para evitar lacunas de 1 estação
    def _pair_with_fallback(primary: str, backup: str, col: str) -> pd.Series:
        return station_frames[primary][col].combine_first(station_frames[backup][col])

    hourly_data: dict[str, pd.DataFrame] = {}
    for st, other in (("A701", "A771"), ("A771", "A701")):
        rain_1h = _pair_with_fallback(st, other, "precipitacao_mm").fillna(0.0).astype("float32")
        rain_3h = rain_1h.rolling(3, min_periods=1).sum().astype("float32")
        rain_6h = rain_1h.rolling(6, min_periods=1).sum().astype("float32")
        temp_c = _pair_with_fallback(st, other, "temp_bulbo_seco_c").astype("float32")
        umidade = _pair_with_fallback(st, other, "umidade_rel_pct").astype("float32")
        vento = _pair_with_fallback(st, other, "vento_velocidade_ms").astype("float32")

        hourly_data[st] = pd.DataFrame(
            {
                "inmet_hour": hourly_idx,
                "rain_1h": rain_1h.to_numpy(dtype=np.float32),
                "rain_3h": rain_3h.to_numpy(dtype=np.float32),
                "rain_6h": rain_6h.to_numpy(dtype=np.float32),
                "temp_c": temp_c.to_numpy(dtype=np.float32),
                "umidade_pct": umidade.to_numpy(dtype=np.float32),
                "vento_ms": vento.to_numpy(dtype=np.float32),
            }
        )

    # Agregados city-wide estritamente sobre horas já completas
    r1_a = station_frames["A701"]["precipitacao_mm"]
    r1_b = station_frames["A771"]["precipitacao_mm"]
    r3_a = r1_a.rolling(3, min_periods=1).sum()
    r3_b = r1_b.rolling(3, min_periods=1).sum()
    r6_a = r1_a.rolling(6, min_periods=1).sum()
    r6_b = r1_b.rolling(6, min_periods=1).sum()

    city_hourly = pd.DataFrame(
        {
            "inmet_hour": hourly_idx,
            "rain_1h_city_max": pd.concat([r1_a, r1_b], axis=1).max(axis=1).fillna(0.0).to_numpy(dtype=np.float32),
            "rain_3h_city_max": pd.concat([r3_a, r3_b], axis=1).max(axis=1).fillna(0.0).to_numpy(dtype=np.float32),
            "rain_6h_city_max": pd.concat([r6_a, r6_b], axis=1).max(axis=1).fillna(0.0).to_numpy(dtype=np.float32),
            "rain_1h_city_mean": pd.concat([r1_a, r1_b], axis=1).mean(axis=1).fillna(0.0).to_numpy(dtype=np.float32),
        }
    )
    city_hourly["is_heavy_rain"] = (
        (city_hourly["rain_1h_city_max"] >= 5.0) | (city_hourly["rain_3h_city_max"] >= 10.0)
    ).astype(np.int8)

    # Alinha cada slot_30min à última hora completa <= t (floor("h"))
    slot_hours = pd.DataFrame({"slot_30min": slots, "inmet_hour": slots.floor("h")})
    city_30m = slot_hours.merge(city_hourly, on="inmet_hour", how="left")

    st_30m: dict[str, pd.DataFrame] = {}
    for st in ("A701", "A771"):
        st_30m[st] = slot_hours.merge(hourly_data[st], on="inmet_hour", how="left")

    frames: list[pd.DataFrame] = []
    for _, r in corridor_mapping.iterrows():
        cid = str(r["corridor_id"])
        st = str(r["nearest_inmet_station"])
        s_df = st_30m[st]
        frames.append(
            pd.DataFrame(
                {
                    "corridor_id": cid,
                    "slot_30min": slots.to_numpy(),
                    "rain_1h": s_df["rain_1h"].to_numpy(dtype=np.float32),
                    "rain_3h": s_df["rain_3h"].to_numpy(dtype=np.float32),
                    "rain_6h": s_df["rain_6h"].to_numpy(dtype=np.float32),
                    "temp_c": s_df["temp_c"].to_numpy(dtype=np.float32),
                    "umidade_pct": s_df["umidade_pct"].to_numpy(dtype=np.float32),
                    "vento_ms": s_df["vento_ms"].to_numpy(dtype=np.float32),
                    "rain_1h_city_max": city_30m["rain_1h_city_max"].to_numpy(dtype=np.float32),
                    "rain_3h_city_max": city_30m["rain_3h_city_max"].to_numpy(dtype=np.float32),
                    "rain_6h_city_max": city_30m["rain_6h_city_max"].to_numpy(dtype=np.float32),
                    "rain_1h_city_mean": city_30m["rain_1h_city_mean"].to_numpy(dtype=np.float32),
                    "is_heavy_rain": city_30m["is_heavy_rain"].to_numpy(dtype=np.int8),
                }
            )
        )
    out = pd.concat(frames, ignore_index=True)
    out["corridor_id"] = pd.Categorical(
        out["corridor_id"], categories=corridor_mapping["corridor_id"].astype(str).tolist()
    )
    return out


def _compute_cgesp_features(
    corridor_mapping: pd.DataFrame,
    slots: pd.DatetimeIndex,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Processa alagamentos históricos CGE-SP com regra estritamente causal `ts_inicio <= t <= ts_fim`."""
    LOGGER.info("Processando alagamentos históricos CGE-SP (estritamente causal)...")
    cge = pd.read_parquet(
        CGESP_PATH,
        columns=["zona", "via", "is_intransitavel", "ts_inicio", "ts_fim"],
    )
    cge["via_norm"] = cge["via"].apply(_normalize_text)
    cge["via_padded"] = " " + cge["via_norm"] + " "

    phrases_by_corridor = _build_corridor_cge_phrases(corridor_mapping)
    corridors = corridor_mapping["corridor_id"].astype(str).tolist()
    c_to_idx = {c: i for i, c in enumerate(corridors)}
    n_c = len(corridors)
    n_t = len(slots)

    # Pré-calcula quais corredores cada evento CGE casa por frase multi-palavra/canônica
    # (N = 4.310 eventos × 60 corredores -> leva < 0.05s)
    event_corridors: list[list[int]] = []
    matched_events = 0
    matched_pairs = 0
    for vp in cge["via_padded"]:
        hits: list[int] = []
        if vp.strip():
            for cid in corridors:
                for ph in phrases_by_corridor[cid]:
                    if f" {ph} " in vp:
                        hits.append(c_to_idx[cid])
                        break
        event_corridors.append(hits)
        if hits:
            matched_events += 1
            matched_pairs += len(hits)

    LOGGER.info(
        "CGE-SP match por frase canônica: %d/%d eventos casaram (%d pares evento-corredor)",
        matched_events,
        len(cge),
        matched_pairs,
    )

    # Alocação densa compacta
    city_total = np.zeros(n_t, dtype=np.int16)
    city_intrans = np.zeros(n_t, dtype=np.int16)
    city_max_elapsed = np.zeros(n_t, dtype=np.float32)

    zones = sorted(corridor_mapping["cgesp_zona"].astype(str).unique().tolist())
    zone_to_idx = {z: i for i, z in enumerate(zones)}
    zone_total = np.zeros((len(zones), n_t), dtype=np.int16)

    corr_active = np.zeros((n_c, n_t), dtype=np.int16)
    corr_intrans = np.zeros((n_c, n_t), dtype=np.int8)

    # Conversão rápida para segundos/slots relativos a PANEL_START
    origin_ns = PANEL_START.value
    step_ns = 30 * 60 * 1_000_000_000
    ts_inicios = cge["ts_inicio"].astype("datetime64[ns]").astype("int64").to_numpy()
    ts_fims = cge["ts_fim"].astype("datetime64[ns]").astype("int64").to_numpy()
    is_intrans_arr = cge["is_intransitavel"].astype(bool).to_numpy()
    zona_arr = cge["zona"].astype(str).to_numpy()

    total_active_event_slots = 0
    for idx in range(len(cge)):
        t_start_ns = ts_inicios[idx]
        t_end_ns = ts_fims[idx]
        if t_end_ns < t_start_ns:
            continue
        # Primeiro slot >= ts_inicio e último slot <= ts_fim
        s_start = int((t_start_ns - origin_ns + step_ns - 1) // step_ns)
        s_end = int((t_end_ns - origin_ns) // step_ns)
        if s_end < 0 or s_start >= n_t:
            continue
        s_start = max(s_start, 0)
        s_end = min(s_end, n_t - 1)
        if s_start > s_end:
            continue

        sl = slice(s_start, s_end + 1)
        n_sl = s_end - s_start + 1
        total_active_event_slots += n_sl

        city_total[sl] += 1
        intrans = bool(is_intrans_arr[idx])
        if intrans:
            city_intrans[sl] += 1

        # Tempo decorrido CAUSAL: (t - ts_inicio) em minutos (>= 0)
        slot_times_ns = origin_ns + np.arange(s_start, s_end + 1, dtype=np.int64) * step_ns
        elapsed_min = ((slot_times_ns - t_start_ns) / 60_000_000_000.0).astype(np.float32)
        np.maximum(city_max_elapsed[sl], elapsed_min, out=city_max_elapsed[sl])

        zi = zone_to_idx.get(zona_arr[idx])
        if zi is not None:
            zone_total[zi, sl] += 1

        for ci in event_corridors[idx]:
            corr_active[ci, sl] += 1
            if intrans:
                corr_intrans[ci, sl] = 1

    # Mapeia cada corredor para sua cgesp_zona
    corr_zone_idx = np.array(
        [zone_to_idx[str(z)] for z in corridor_mapping["cgesp_zona"]], dtype=np.int32
    )
    corr_zone_active = zone_total[corr_zone_idx]  # (N_c, N_t)

    stats = {
        "n_events": int(len(cge)),
        "matched_events": matched_events,
        "matched_event_corridor_pairs": matched_pairs,
        "total_active_event_slots": total_active_event_slots,
        "city_slots_with_active_flood": int((city_total > 0).sum()),
        "corridor_slots_with_active_flood": int((corr_active > 0).sum()),
        "corridor_slots_with_intransitavel": int((corr_intrans > 0).sum()),
    }

    out = pd.DataFrame(
        {
            "corridor_id": pd.Categorical(np.repeat(corridors, n_t), categories=corridors),
            "slot_30min": np.tile(slots.to_numpy(), n_c),
            "cge_city_active_total": np.tile(city_total, n_c),
            "cge_city_active_intransitavel": np.tile(city_intrans, n_c),
            "cge_city_max_elapsed_min": np.tile(city_max_elapsed, n_c),
            "cge_zone_active_total": corr_zone_active.ravel(),
            "cge_corridor_active_count": corr_active.ravel(),
            "cge_corridor_active_intransitavel": corr_intrans.ravel(),
        }
    )
    return out, stats


def _compute_static_and_calendar_features(
    corridor_mapping: pd.DataFrame,
    slots: pd.DatetimeIndex,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Calcula atributos estáticos dos corredores e features de calendário/feriados SP."""
    LOGGER.info("Calculando features estáticas e de calendário/feriados SP...")
    regioes = sorted(corridor_mapping["regiao_moda"].astype(str).unique().tolist())
    regiao_to_code = {r: np.int8(i) for i, r in enumerate(regioes)}

    static_df = pd.DataFrame(
        {
            "corridor_id": pd.Categorical(
                corridor_mapping["corridor_id"].astype(str),
                categories=corridor_mapping["corridor_id"].astype(str).tolist(),
            ),
            "has_active_bus_corridor": corridor_mapping["has_active_bus_corridor"].astype(np.int8),
            "corridor_length_km": (corridor_mapping["length_m"] / 1000.0).astype(np.float32),
            "corridor_rank_pre2023": corridor_mapping["rank_2019_2022"].astype(np.int16),
            "regiao_code": corridor_mapping["regiao_moda"].astype(str).map(regiao_to_code).astype(np.int8),
        }
    )

    holidays = _sp_holidays_set([2019, 2020, 2021, 2022, 2023])
    hour = slots.hour.to_numpy(dtype=np.int8)
    minute = slots.minute.to_numpy(dtype=np.int8)
    slot_of_day = (hour.astype(np.int16) * 2 + (minute >= 30).astype(np.int16)).astype(np.int8)
    dow = slots.day_of_week.to_numpy(dtype=np.int8)
    month = slots.month.to_numpy(dtype=np.int8)
    year = slots.year.to_numpy(dtype=np.int16)
    is_weekend = (dow >= 5).astype(np.int8)
    is_holiday = pd.Series(slots.date).isin(holidays).to_numpy(dtype=np.int8)
    is_covid = np.isin(year, [2020, 2021]).astype(np.int8)

    hour_frac = hour.astype(np.float32) + minute.astype(np.float32) / 60.0
    cal_df = pd.DataFrame(
        {
            "slot_30min": slots.to_numpy(),
            "hour": hour,
            "minute": minute,
            "slot_of_day": slot_of_day,
            "dow": dow,
            "month": month,
            "year": year,
            "is_weekend": is_weekend,
            "is_holiday_sp": is_holiday,
            "is_covid_period": is_covid,
            "hour_sin": np.sin(2.0 * np.pi * hour_frac / 24.0).astype(np.float32),
            "hour_cos": np.cos(2.0 * np.pi * hour_frac / 24.0).astype(np.float32),
            "dow_sin": np.sin(2.0 * np.pi * dow.astype(np.float32) / 7.0).astype(np.float32),
            "dow_cos": np.cos(2.0 * np.pi * dow.astype(np.float32) / 7.0).astype(np.float32),
        }
    )
    return static_df, cal_df


# ---------------------------------------------------------------------------
# Pipeline Entry Point
# ---------------------------------------------------------------------------


def build_dataset() -> tuple[pd.DataFrame, dict[str, Any]]:
    """Executa o pipeline completo e grava Parquet + JSON manifest de esquema."""
    cet_df = pd.read_parquet(CET_PATH)
    corridor_mapping = pd.read_parquet(CORRIDOR_MAPPING_PATH)
    adj_df = pd.read_parquet(CORRIDOR_ADJ_PATH)

    # Alinha ordem de categorias de corridor_mapping à de cet_df
    cat_order = list(cet_df["corridor_id"].cat.categories)
    corridor_mapping = (
        corridor_mapping.set_index("corridor_id").loc[cat_order].reset_index()
    )

    panel, pivot_m = _compute_cet_features(cet_df)
    slots = pivot_m.index

    graph_df = _compute_graph_features(pivot_m, adj_df)
    panel = panel.merge(graph_df, on=["corridor_id", "slot_30min"], how="left")
    del graph_df

    infosiga_df = _compute_infosiga_features(corridor_mapping, slots)
    panel = panel.merge(infosiga_df, on=["corridor_id", "slot_30min"], how="left")
    del infosiga_df

    inmet_df = _compute_inmet_features(corridor_mapping, slots)
    panel = panel.merge(inmet_df, on=["corridor_id", "slot_30min"], how="left")
    del inmet_df

    cge_df, cge_stats = _compute_cgesp_features(corridor_mapping, slots)
    panel = panel.merge(cge_df, on=["corridor_id", "slot_30min"], how="left")
    del cge_df

    static_df, cal_df = _compute_static_and_calendar_features(corridor_mapping, slots)
    panel = panel.merge(static_df, on="corridor_id", how="left")
    panel = panel.merge(cal_df, on="slot_30min", how="left")
    del static_df, cal_df

    # Ordenação canônica de colunas e linhas (preservando corridor_id como category)
    ordered_cols = KEY_COLS + TARGET_COLS + METADATA_COLS + FEATURE_COLS
    panel = panel[ordered_cols].copy()
    panel["corridor_id"] = pd.Categorical(panel["corridor_id"], categories=cat_order)
    panel = panel.sort_values(KEY_COLS, kind="mergesort").reset_index(drop=True)

    # Asserts de contrato de esquema e integridade
    assert not (set(METADATA_COLS) & set(FEATURE_COLS)), "METADATA_COLS vazou em FEATURE_COLS!"
    assert not (set(TARGET_COLS) & set(FEATURE_COLS)), "TARGET_COLS vazou em FEATURE_COLS!"
    assert not (set(KEY_COLS) & set(FEATURE_COLS)), "KEY_COLS vazou em FEATURE_COLS!"
    assert panel["target_t30"].isna().sum() == 60, "target_t30 deve ter exatamente 60 NaNs no tail!"
    assert panel["target_t60"].isna().sum() == 120, "target_t60 deve ter exatamente 120 NaNs no tail!"
    assert int(panel.duplicated(subset=KEY_COLS).sum()) == 0, "Duplicatas encontradas nas chaves!"

    # Salvar Parquet e JSON manifest
    LOGGER.info("Salvando painel em %s ...", OUTPUT_PANEL_PATH)
    panel.to_parquet(OUTPUT_PANEL_PATH, index=False, compression="zstd")

    schema_manifest: dict[str, Any] = {
        "KEY_COLS": KEY_COLS,
        "TARGET_COLS": TARGET_COLS,
        "METADATA_COLS": METADATA_COLS,
        "FEATURE_COLS": FEATURE_COLS,
        "feature_groups": {
            "autoregressive": AUTOREGRESSIVE_COLS,
            "graph": GRAPH_COLS,
            "infosiga": INFOSIGA_COLS,
            "inmet": INMET_COLS,
            "cgesp": CGESP_COLS,
            "static": STATIC_COLS,
            "calendar": CALENDAR_COLS,
        },
        "n_rows": int(len(panel)),
        "n_cols": int(panel.shape[1]),
        "n_corridors": int(panel["corridor_id"].nunique()),
        "date_min": str(panel["slot_30min"].min()),
        "date_max": str(panel["slot_30min"].max()),
        "heavy_rain_rule": HEAVY_RAIN_RULE,
        "cgesp_stats": cge_stats,
    }
    OUTPUT_SCHEMA_PATH.write_text(json.dumps(schema_manifest, indent=2, ensure_ascii=False))
    LOGGER.info("Manifest de esquema salvo em %s", OUTPUT_SCHEMA_PATH)
    return panel, schema_manifest


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    panel, manifest = build_dataset()

    size_mb = OUTPUT_PANEL_PATH.stat().st_size / (1024 * 1024)
    LOGGER.info("=== RESUMO FINAL ===")
    LOGGER.info("Shape: %s | Arquivo: %.2f MB", panel.shape, size_mb)
    LOGGER.info(
        "Colunas: keys=%d, targets=%d, metadata=%d, features=%d",
        len(KEY_COLS),
        len(TARGET_COLS),
        len(METADATA_COLS),
        len(FEATURE_COLS),
    )
    LOGGER.info(
        "Período: %s .. %s", manifest["date_min"], manifest["date_max"]
    )
    LOGGER.info("Heavy-rain slots: %.2f%%", 100.0 * float(panel["is_heavy_rain"].mean()))
    LOGGER.info("Infosiga victim 1h sum: %d | notificacao 1h sum: %d | severe 3h sum: %d",
                int(panel["infosiga_victim_1h"].sum()),
                int(panel["infosiga_notificacao_1h"].sum()),
                int(panel["infosiga_severe_3h"].sum()))
    LOGGER.info("CGE-SP stats: %s", manifest["cgesp_stats"])

    nulls = panel.isna().sum()
    nonzero_nulls = nulls[nulls > 0]
    if len(nonzero_nulls) > 0:
        LOGGER.info("Colunas com NaN (%d):\n%s", len(nonzero_nulls), nonzero_nulls.to_string())
    else:
        LOGGER.info("Nenhuma coluna com NaN.")


if __name__ == "__main__":
    main()
