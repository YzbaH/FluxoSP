import logging
import re
import sys
import time
import unicodedata
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import requests

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

CKAN_PACKAGE_SHOW_URL = (
    "https://dados.prefeitura.sp.gov.br/api/3/action/package_show"
    "?id=base-de-dados-sobre-lentidao-por-trechos-cet"
)
DEFAULT_YEARS: Tuple[int, ...] = (2019, 2020, 2021, 2022, 2023)
DEFAULT_TOP_N = 60
DEFAULT_RAW_DIR = ROOT_DIR / "data" / "raw" / "cet"
DEFAULT_PROCESSED_DIR = ROOT_DIR / "data" / "processed"
DEFAULT_PANEL_FILE = DEFAULT_PROCESSED_DIR / "cet_lentidao_trechos_sp.parquet"
DEFAULT_SUMMARY_FILE = DEFAULT_PROCESSED_DIR / "cet_corridors_summary.parquet"

REQUEST_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
    )
}
WHITESPACE_RE = re.compile(r"\s+")


def _fold_accents(text: str) -> str:
    """Remove combining diacritical marks while preserving base ASCII characters."""
    decomposed = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch))


def _normalize_text_series(series: pd.Series, fold_accents: bool = False) -> pd.Series:
    """Strip, collapse internal whitespace, and uppercase a string Series."""
    cleaned = series.astype(str).str.strip().str.replace(WHITESPACE_RE, " ", regex=True).str.upper()
    if fold_accents:
        cleaned = cleaned.map(_fold_accents)
    return cleaned


def _fetch_cet_csv_urls(
    years: Sequence[int],
    timeout: int = 30,
    max_retries: int = 3,
    session: Optional[requests.Session] = None,
) -> Dict[int, str]:
    """Query PMSP CKAN API and return {year: csv_download_url} for requested years."""
    owns_session = session is None
    http = session if session is not None else requests.Session()
    last_err: Optional[Exception] = None
    payload: Optional[dict] = None

    try:
        for attempt in range(1, max_retries + 1):
            try:
                resp = http.get(CKAN_PACKAGE_SHOW_URL, headers=REQUEST_HEADERS, timeout=timeout)
                resp.raise_for_status()
                payload = resp.json()
                break
            except (requests.RequestException, ValueError) as exc:
                last_err = exc
                if attempt < max_retries:
                    wait_s = min(2 ** (attempt - 1), 8)
                    logger.warning(
                        f"Tentativa {attempt}/{max_retries} falhou ao consultar CKAN CET: {exc}. "
                        f"Repetindo em {wait_s}s..."
                    )
                    time.sleep(wait_s)
    finally:
        if owns_session:
            http.close()

    if payload is None:
        raise RuntimeError(
            f"Falha ao consultar API CKAN da PMSP após {max_retries} tentativas: {last_err}"
        )

    resources = payload.get("result", {}).get("resources", [])
    csv_urls: Dict[int, str] = {}
    for year in years:
        year_str = str(year)
        for res in resources:
            fmt = str(res.get("format", "")).strip().upper().lstrip(".")
            name = str(res.get("name", ""))
            url = str(res.get("url", ""))
            if fmt != "CSV":
                continue
            if year_str in name or year_str in url:
                csv_urls[year] = url
                break

    missing = [y for y in years if y not in csv_urls]
    if missing:
        raise RuntimeError(f"Recursos CSV não encontrados na API CKAN para os anos: {missing}")
    return csv_urls


def download_cet_csvs(
    years: Sequence[int] = DEFAULT_YEARS,
    raw_dir: Optional[Path | str] = None,
    overwrite: bool = False,
    timeout: int = 120,
    max_retries: int = 3,
) -> Dict[int, Path]:
    """
    Download CET Lentidão por Trechos CSV files idempotently with caching and retries.

    Files are saved as ``data/raw/cet/lentidao_trechos_<year>.csv``.
    """
    out_dir = Path(raw_dir) if raw_dir is not None else DEFAULT_RAW_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    paths: Dict[int, Path] = {}
    years_to_fetch: List[int] = []
    for year in years:
        dest = out_dir / f"lentidao_trechos_{year}.csv"
        paths[year] = dest
        if dest.exists() and dest.stat().st_size > 0 and not overwrite:
            logger.info(f"[{year}] Cache existente ({dest.stat().st_size:,} bytes): {dest}")
        else:
            years_to_fetch.append(year)

    if not years_to_fetch:
        return paths

    with requests.Session() as session:
        csv_urls = _fetch_cet_csv_urls(
            years=years_to_fetch,
            timeout=min(timeout, 60),
            max_retries=max_retries,
            session=session,
        )
        for year in years_to_fetch:
            url = csv_urls[year]
            dest = paths[year]
            tmp_dest = dest.with_suffix(".csv.part")
            last_err: Optional[Exception] = None

            for attempt in range(1, max_retries + 1):
                try:
                    logger.info(f"[{year}] Baixando {url} (tentativa {attempt}/{max_retries})...")
                    with session.get(
                        url, headers=REQUEST_HEADERS, stream=True, timeout=timeout
                    ) as resp:
                        resp.raise_for_status()
                        with open(tmp_dest, "wb") as fh:
                            for chunk in resp.iter_content(chunk_size=1024 * 1024):
                                if chunk:
                                    fh.write(chunk)
                    tmp_dest.replace(dest)
                    logger.info(f"[{year}] Salvo ({dest.stat().st_size:,} bytes): {dest}")
                    last_err = None
                    break
                except requests.RequestException as exc:
                    last_err = exc
                    if tmp_dest.exists():
                        tmp_dest.unlink()
                    if attempt < max_retries:
                        wait_s = min(2 ** (attempt - 1), 8)
                        logger.warning(
                            f"[{year}] Erro no download ({exc}). Repetindo em {wait_s}s..."
                        )
                        time.sleep(wait_s)

            if last_err is not None:
                raise RuntimeError(
                    f"[{year}] Falha ao baixar CSV CET após {max_retries} tentativas: {last_err}"
                )

    return paths


def _parse_cet_timestamps(raw_dates: pd.Series, year: int) -> pd.Series:
    """
    Parse CET ``data`` strings explicitly without dateutil fallback.

    Handles:
      - 2019–2020: ``d/m/yy H:M`` (``%d/%m/%y %H:%M``)
      - 2021–2023: ``dd/mm/yyyy HH:MM`` (``%d/%m/%Y %H:%M``)
      - 2021 edge case: 18 date-only rows ``dd/mm/yyyy`` (interpreted as ``00:00:00``)
    """
    cleaned = raw_dates.astype(str).str.strip()
    if year <= 2020:
        parsed = pd.to_datetime(cleaned, format="%d/%m/%y %H:%M", errors="coerce")
        fallback_mask = parsed.isna()
        if fallback_mask.any():
            parsed.loc[fallback_mask] = pd.to_datetime(
                cleaned.loc[fallback_mask], format="%d/%m/%y", errors="coerce"
            )
    else:
        parsed = pd.to_datetime(cleaned, format="%d/%m/%Y %H:%M", errors="coerce")
        fallback_mask = parsed.isna()
        if fallback_mask.any():
            n_date_only = int(fallback_mask.sum())
            parsed.loc[fallback_mask] = pd.to_datetime(
                cleaned.loc[fallback_mask], format="%d/%m/%Y", errors="coerce"
            )
            logger.info(
                f"[{year}] {n_date_only} linha(s) com data sem hora ('dd/mm/yyyy') "
                "interpretadas como 00:00:00."
            )

    n_nat = int(parsed.isna().sum())
    if n_nat > 0:
        bad_samples = cleaned.loc[parsed.isna()].head(5).tolist()
        raise ValueError(
            f"[{year}] {n_nat} timestamp(s) inválido(s) (NaT) ao parsear coluna 'data'. "
            f"Exemplos: {bad_samples}"
        )

    wrong_year_mask = parsed.dt.year != year
    if wrong_year_mask.any():
        bad_years = parsed.loc[wrong_year_mask].dt.year.value_counts().to_dict()
        raise ValueError(
            f"[{year}] {int(wrong_year_mask.sum())} linha(s) com ano diferente do arquivo fonte: "
            f"{bad_years}"
        )

    # Local America/Sao_Paulo wall-clock time floored to 30-min slot, stored as tz-naive datetime64[us]
    return parsed.dt.floor("30min").astype("datetime64[us]")


def load_and_normalize_cet_year(csv_path: Path, year: int) -> pd.DataFrame:
    """Load, inspect, normalize, and deduplicate one annual CET CSV file."""
    df = pd.read_csv(
        csv_path,
        sep=";",
        encoding="latin-1",
        dtype=str,
        keep_default_na=False,
    )
    df.columns = [str(c).strip().lower().lstrip("\ufeff") for c in df.columns]

    region_col = "nome_regiao" if "nome_regiao" in df.columns else "regiao"
    required = {"data", "corredor", "sentido", "expressa", "descricao", "tamanho", region_col}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"[{year}] Colunas obrigatórias ausentes em {csv_path}: {sorted(missing)}")

    n_raw = len(df)
    expressa_counts = df["expressa"].str.strip().str.upper().value_counts().to_dict()
    slot_30min = _parse_cet_timestamps(df["data"], year=year)

    tamanho_clean = df["tamanho"].str.strip().str.replace(",", ".", regex=False)
    tamanho_m = pd.to_numeric(tamanho_clean, errors="coerce")
    if tamanho_m.isna().any():
        bad = df.loc[tamanho_m.isna(), "tamanho"].head(5).tolist()
        raise ValueError(
            f"[{year}] {int(tamanho_m.isna().sum())} valor(es) inválido(s) em 'tamanho'. Ex: {bad}"
        )
    if (tamanho_m < 0).any():
        raise ValueError(f"[{year}] {(tamanho_m < 0).sum()} valor(es) negativo(s) em 'tamanho'.")

    corredor_norm = _normalize_text_series(df["corredor"])
    # Accent-fold sentido to merge known drift ('UNICO//' vs 'ÚNICO//')
    sentido_norm = _normalize_text_series(df["sentido"], fold_accents=True)
    expressa_norm = _normalize_text_series(df["expressa"])
    descricao_norm = _normalize_text_series(df["descricao"])
    regiao_norm = _normalize_text_series(df[region_col])

    out = pd.DataFrame(
        {
            "slot_30min": slot_30min,
            "corredor": corredor_norm,
            "sentido": sentido_norm,
            "corridor_id": corredor_norm + " | " + sentido_norm,
            "expressa": expressa_norm,
            "descricao": descricao_norm,
            "tamanho_m": tamanho_m.astype("float64"),
            "regiao": regiao_norm,
        }
    )

    dedup_subset = ["slot_30min", "corredor", "sentido", "expressa", "descricao", "tamanho_m", "regiao"]
    n_dups = int(out.duplicated(subset=dedup_subset).sum())
    if n_dups > 0:
        logger.warning(
            f"[{year}] Removendo {n_dups:,} linha(s) exatamente duplicada(s) "
            f"(ex: mês duplicado na exportação CET)."
        )
        out = out.drop_duplicates(subset=dedup_subset, keep="first").reset_index(drop=True)

    logger.info(
        f"[{year}] Normalizado: raw={n_raw:,} -> dedup={len(out):,} | "
        f"expressa={expressa_counts} | "
        f"corredores={out['corredor'].nunique()} | pares={out['corridor_id'].nunique()} | "
        f"min={out['slot_30min'].min()} | max={out['slot_30min'].max()}"
    )
    return out


def compute_citywide_weekday_outages(raw_df: pd.DataFrame) -> pd.DataFrame:
    """
    Detect weekday (Mon–Fri) city-wide reporting outages across ALL raw corridors.

    A day is flagged if the total city-wide sum of ``tamanho_m`` during 08:00–19:00
    (inclusive) is 0.0 across all corridors.
    """
    start_date = pd.Timestamp(f"{raw_df['slot_30min'].dt.year.min()}-01-01")
    end_date = pd.Timestamp(f"{raw_df['slot_30min'].dt.year.max()}-12-31")
    all_weekdays = pd.date_range(start_date, end_date, freq="D")
    all_weekdays = all_weekdays[all_weekdays.day_of_week < 5]

    daytime = raw_df[(raw_df["slot_30min"].dt.hour >= 8) & (raw_df["slot_30min"].dt.hour <= 19)]
    daily_sum = daytime.groupby(daytime["slot_30min"].dt.normalize())["tamanho_m"].sum()

    weekday_totals = daily_sum.reindex(all_weekdays, fill_value=0.0)
    outages = weekday_totals[weekday_totals == 0.0]

    outage_df = pd.DataFrame(
        {
            "date": outages.index,
            "weekday": outages.index.day_name(),
            "extensao_08h_19h_m": outages.values,
        }
    )
    logger.info(
        f"Diagnóstico de outages (dias úteis Mon-Fri, 08:00-19:00, todos os corredores): "
        f"{len(outage_df)} dias com 0.0 m."
    )
    if not outage_df.empty:
        dates_str = ", ".join(d.strftime("%Y-%m-%d") for d in outage_df["date"])
        logger.info(f"Datas sem reporte diurno em dia útil: {dates_str}")
    return outage_df


def build_corridor_summary(raw_df: pd.DataFrame, top_n: int = DEFAULT_TOP_N) -> pd.DataFrame:
    """
    Rank all (corredor, sentido) pairs strictly by 2019–2022 cumulative congestion.

    2023 is STRICTLY excluded from ranking and selection (zero future leakage).
    """
    is_pre2023 = raw_df["slot_30min"].dt.year <= 2022
    pre2023 = raw_df.loc[is_pre2023]
    y2023 = raw_df.loc[~is_pre2023]

    # Mode region per corridor_id (computed on 2019–2022 to stay leak-free, fallback to all)
    regiao_moda_pre = (
        pre2023.groupby(["corridor_id", "regiao"]).size().reset_index(name="cnt")
        .sort_values(["corridor_id", "cnt", "regiao"], ascending=[True, False, True])
        .drop_duplicates(subset=["corridor_id"])
        .set_index("corridor_id")["regiao"]
    )
    regiao_moda_all = (
        raw_df.groupby(["corridor_id", "regiao"]).size().reset_index(name="cnt")
        .sort_values(["corridor_id", "cnt", "regiao"], ascending=[True, False, True])
        .drop_duplicates(subset=["corridor_id"])
        .set_index("corridor_id")["regiao"]
    )

    base = raw_df[["corridor_id", "corredor", "sentido"]].drop_duplicates(subset=["corridor_id"])
    ext_pre = pre2023.groupby("corridor_id")["tamanho_m"].sum()
    ext_2023 = y2023.groupby("corridor_id")["tamanho_m"].sum()
    nz_slots_pre = (
        pre2023.groupby(["corridor_id", "slot_30min"])["tamanho_m"]
        .sum()
        .gt(0)
        .groupby("corridor_id")
        .sum()
    )

    summary = base.copy()
    summary["regiao_moda"] = (
        summary["corridor_id"].map(regiao_moda_pre).fillna(summary["corridor_id"].map(regiao_moda_all))
    )
    summary["total_extensao_2019_2022_m"] = (
        summary["corridor_id"].map(ext_pre).fillna(0.0).astype("float64")
    )
    summary["total_extensao_2023_m"] = (
        summary["corridor_id"].map(ext_2023).fillna(0.0).astype("float64")
    )
    summary["n_nonzero_slots_2019_2022"] = (
        summary["corridor_id"].map(nz_slots_pre).fillna(0).astype("int32")
    )

    summary = summary.sort_values(
        ["total_extensao_2019_2022_m", "n_nonzero_slots_2019_2022", "corridor_id"],
        ascending=[False, False, True],
    ).reset_index(drop=True)
    summary["rank_2019_2022"] = np.arange(1, len(summary) + 1, dtype=np.int32)
    summary["is_selected_top_n"] = summary["rank_2019_2022"] <= top_n

    total_pre = summary["total_extensao_2019_2022_m"].sum()
    total_23 = summary["total_extensao_2023_m"].sum()
    sel = summary[summary["is_selected_top_n"]]
    cov_pre = (sel["total_extensao_2019_2022_m"].sum() / total_pre * 100.0) if total_pre > 0 else 0.0
    cov_23 = (sel["total_extensao_2023_m"].sum() / total_23 * 100.0) if total_23 > 0 else 0.0

    logger.info(
        f"Seleção Top-{top_n} (estritamente 2019–2022, sem vazamento de 2023): "
        f"{len(sel)}/{len(summary)} pares | "
        f"Cobertura 2019–2022: {cov_pre:.2f}% | Cobertura 2023: {cov_23:.2f}%"
    )
    return summary


def build_dense_panel(
    raw_df: pd.DataFrame,
    selected_corridor_ids: Sequence[str],
    start_year: int = 2019,
    end_year: int = 2023,
) -> pd.DataFrame:
    """
    Build dense zero-filled 30-min panel for selected corridors over [start_year, end_year].
    """
    selected_sorted = sorted(selected_corridor_ids)
    filtered = raw_df[raw_df["corridor_id"].isin(selected_sorted)].copy()
    filtered["extensao_expressa_part_m"] = np.where(
        filtered["expressa"] == "E", filtered["tamanho_m"], 0.0
    )

    agg = (
        filtered.groupby(["corridor_id", "slot_30min"], as_index=False)
        .agg(
            extensao_m=("tamanho_m", "sum"),
            extensao_expressa_m=("extensao_expressa_part_m", "sum"),
            n_trechos_ativos=("tamanho_m", "size"),
        )
    )

    grid_slots = pd.date_range(
        start=f"{start_year}-01-01 00:00:00",
        end=f"{end_year}-12-31 23:30:00",
        freq="30min",
    ).astype("datetime64[us]")

    n_corridors = len(selected_sorted)
    n_slots = len(grid_slots)
    panel = pd.DataFrame(
        {
            "corridor_id": np.repeat(selected_sorted, n_slots),
            "slot_30min": np.tile(grid_slots, n_corridors),
        }
    )
    panel = panel.merge(agg, on=["corridor_id", "slot_30min"], how="left")
    panel["extensao_m"] = panel["extensao_m"].fillna(0.0).astype("float32")
    panel["extensao_expressa_m"] = panel["extensao_expressa_m"].fillna(0.0).astype("float32")
    panel["n_trechos_ativos"] = panel["n_trechos_ativos"].fillna(0).astype("int16")
    panel["corridor_id"] = pd.Categorical(panel["corridor_id"], categories=selected_sorted, ordered=True)
    panel = panel.sort_values(["corridor_id", "slot_30min"]).reset_index(drop=True)

    expected_rows = n_corridors * n_slots
    assert len(panel) == expected_rows, f"Expected {expected_rows} rows, got {len(panel)}"
    assert not panel.duplicated(subset=["corridor_id", "slot_30min"]).any(), "Duplicate keys found!"
    assert (panel["extensao_m"] >= 0).all(), "Negative extensao_m found!"
    assert (panel["extensao_expressa_m"] >= 0).all(), "Negative extensao_expressa_m found!"
    assert panel.isna().sum().sum() == 0, f"Unexpected NaNs:\n{panel.isna().sum()}"

    logger.info(
        f"Painel denso verificado: shape={panel.shape} | "
        f"slots={n_slots:,} | corredores={n_corridors} | "
        f"non-zero={(panel['extensao_m'] > 0).sum():,} "
        f"({(panel['extensao_m'] > 0).mean() * 100:.2f}%)"
    )
    return panel


def run_cet_ingestion(
    years: Sequence[int] = DEFAULT_YEARS,
    top_n: int = DEFAULT_TOP_N,
    raw_dir: Optional[Path | str] = None,
    panel_output: Optional[Path | str] = None,
    summary_output: Optional[Path | str] = None,
    overwrite_raw: bool = False,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Execute end-to-end CET Lentidão por Trechos ingestion pipeline."""
    panel_path = Path(panel_output) if panel_output is not None else DEFAULT_PANEL_FILE
    summary_path = Path(summary_output) if summary_output is not None else DEFAULT_SUMMARY_FILE
    panel_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.parent.mkdir(parents=True, exist_ok=True)

    csv_paths = download_cet_csvs(years=years, raw_dir=raw_dir, overwrite=overwrite_raw)
    yearly_dfs = [load_and_normalize_cet_year(csv_paths[y], year=y) for y in years]
    raw_df = pd.concat(yearly_dfs, ignore_index=True)

    outage_df = compute_citywide_weekday_outages(raw_df)
    summary_df = build_corridor_summary(raw_df, top_n=top_n)
    selected_ids = summary_df.loc[summary_df["is_selected_top_n"], "corridor_id"].tolist()

    panel_df = build_dense_panel(
        raw_df=raw_df,
        selected_corridor_ids=selected_ids,
        start_year=min(years),
        end_year=max(years),
    )

    summary_df.to_parquet(summary_path, index=False)
    panel_df.to_parquet(panel_path, index=False)
    logger.info(f"Resumo salvo: {summary_path} ({summary_path.stat().st_size:,} bytes)")
    logger.info(f"Painel salvo: {panel_path} ({panel_path.stat().st_size:,} bytes)")
    return panel_df, summary_df, outage_df


if __name__ == "__main__":
    run_cet_ingestion()
