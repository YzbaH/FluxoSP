import argparse
import concurrent.futures
import logging
import os
import re
import sys
import threading
import time
from datetime import date, datetime, timedelta
from html.parser import HTMLParser
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
import requests

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

CGESP_URL = "https://www.cgesp.org/v3/alagamentos.jsp"
DEFAULT_RAW_DIR = ROOT_DIR / "data" / "raw" / "cgesp"
DEFAULT_OUTPUT_PARQUET = ROOT_DIR / "data" / "processed" / "cgesp_alagamentos_sp.parquet"
DEFAULT_START_DATE = "2019-01-01"
DEFAULT_END_DATE = "2023-12-31"
DEFAULT_WORKERS = 2
DEFAULT_DELAY_SECONDS = 0.5
DEFAULT_TIMEOUT = 30
DEFAULT_MAX_RETRIES = 4
DEFAULT_IMPUTE_HOURS = 6

STATUS_CLASSES = {
    "inativo-intransitavel",
    "ativo-intransitavel",
    "inativo-transitavel",
    "ativo-transitavel",
}

REQUEST_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
    ),
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "pt-BR,pt;q=0.9,en-US;q=0.8,en;q=0.7",
}

_TIME_RANGE_RE = re.compile(
    r"\bDe\s+(\d{1,2}:\d{2})(?:\s*(?:a|às|as|-|até|ate)\s*(\d{1,2}:\d{2}))?\b",
    re.IGNORECASE,
)
_SUMMARY_RE = re.compile(
    r"<h1>\s*(?:Transitáveis|Intransitáveis)\s*=\s*(\d+)\s*pts\s*</h1>",
    re.IGNORECASE,
)
_SENTIDO_RE = re.compile(r"^\s*Sentido\s*:\s*(.*)$", re.IGNORECASE)
_REFERENCIA_RE = re.compile(r"^\s*Refer[êe]ncia\s*:\s*(.*)$", re.IGNORECASE)
_WHITESPACE_RE = re.compile(r"\s+")

_THREAD_LOCAL = threading.local()
_RATE_LIMIT_LOCK = threading.Lock()
_RATE_LIMIT_UNTIL = 0.0

OUTPUT_COLUMNS = [
    "data",
    "zona",
    "bairro",
    "via",
    "sentido",
    "referencia",
    "hora_inicio",
    "hora_fim",
    "status_raw",
    "is_intransitavel",
    "is_ativo_pagina",
    "ts_inicio",
    "ts_fim",
    "ts_fim_imputed",
]


def _clean_text(value: Optional[str]) -> Optional[str]:
    if value is None:
        return None
    cleaned = _WHITESPACE_RE.sub(" ", value).strip()
    return cleaned if cleaned else None


def _get_session() -> requests.Session:
    """Retorna uma requests.Session dedicada à thread atual (HTTP keep-alive)."""
    session = getattr(_THREAD_LOCAL, "session", None)
    if session is None:
        session = requests.Session()
        session.headers.update(REQUEST_HEADERS)
        _THREAD_LOCAL.session = session
    return session


def _cache_path(day: date, raw_dir: Path) -> Path:
    return raw_dir / f"{day.year:04d}" / f"{day.isoformat()}.html"


def is_valid_cgesp_html(html: str) -> bool:
    """Verifica se o HTML retornado pelo CGE-SP está completo e não é página de erro."""
    if not html or len(html) < 2000:
        return False
    lower = html.lower()
    return (
        "alagamentos - cge" in lower
        and "col-alagamentos-resumo" in lower
        and "</html>" in lower
    )


def parse_summary_total(html: str) -> Optional[int]:
    """Soma os totais do bloco de resumo da página (ativos + inativos)."""
    matches = _SUMMARY_RE.findall(html)
    if not matches:
        return None
    return sum(int(m) for m in matches)


def iter_dates(start_date: date, end_date: date) -> List[date]:
    if end_date < start_date:
        raise ValueError(f"end_date ({end_date}) anterior a start_date ({start_date})")
    n_days = (end_date - start_date).days + 1
    return [start_date + timedelta(days=i) for i in range(n_days)]


def _parse_hhmm(time_str: Optional[str]) -> Optional[Tuple[int, int]]:
    """Converte 'HH:MM' em (hora, minuto), aceitando inclusive '24:00'."""
    if not time_str:
        return None
    parts = time_str.strip().split(":")
    if len(parts) != 2:
        return None
    try:
        hour, minute = int(parts[0]), int(parts[1])
    except ValueError:
        return None
    if hour == 24 and minute == 0:
        return (24, 0)
    if 0 <= hour <= 23 and 0 <= minute <= 59:
        return (hour, minute)
    return None


def _build_timestamp(day: date, time_str: Optional[str]) -> Optional[datetime]:
    parsed = _parse_hhmm(time_str)
    if parsed is None:
        return None
    hour, minute = parsed
    if hour == 24:
        return datetime(day.year, day.month, day.day) + timedelta(days=1)
    return datetime(day.year, day.month, day.day, hour, minute)


def _normalize_hhmm(time_str: Optional[str]) -> Optional[str]:
    parsed = _parse_hhmm(time_str)
    if parsed is None:
        return None
    return f"{parsed[0]:02d}:{parsed[1]:02d}"


def _parse_local_field(lines: List[str]) -> Tuple[Optional[str], Optional[str], Optional[str]]:
    """Extrai (hora_inicio, hora_fim, via) de <li class='arial-descr-alag col-local'>."""
    cleaned = [c for c in (_clean_text(ln) for ln in lines) if c]
    if not cleaned:
        return None, None, None

    hora_inicio: Optional[str] = None
    hora_fim: Optional[str] = None
    via_parts: List[str] = []

    for idx, line in enumerate(cleaned):
        if idx == 0:
            match = _TIME_RANGE_RE.search(line)
            if match:
                hora_inicio = _normalize_hhmm(match.group(1))
                hora_fim = _normalize_hhmm(match.group(2)) if match.group(2) else None
                remainder = _clean_text(line[match.end() :])
                if remainder:
                    if hora_fim is None and remainder.lower() in {"a", "às", "as", "-", "até", "ate"}:
                        remainder = None
                if remainder:
                    via_parts.append(remainder)
                continue
        via_parts.append(line)

    via = _clean_text(" ".join(via_parts)) if via_parts else None
    return hora_inicio, hora_fim, via


def _parse_details_field(lines: List[str]) -> Tuple[Optional[str], Optional[str]]:
    """Extrai (sentido, referencia) de <li class='arial-descr-alag'>."""
    sentido: Optional[str] = None
    referencia: Optional[str] = None
    for raw in lines:
        line = _clean_text(raw)
        if not line:
            continue
        m_sent = _SENTIDO_RE.match(line)
        if m_sent:
            sentido = _clean_text(m_sent.group(1))
            continue
        m_ref = _REFERENCIA_RE.match(line)
        if m_ref:
            referencia = _clean_text(m_ref.group(1))
            continue
    return sentido, referencia


def _build_event_timestamps(
    day: date,
    hora_inicio: Optional[str],
    hora_fim: Optional[str],
    impute_hours: int = DEFAULT_IMPUTE_HOURS,
) -> Tuple[Optional[datetime], Optional[datetime], bool]:
    """
    Constrói (ts_inicio, ts_fim, ts_fim_imputed) em horário local naive (America/Sao_Paulo).

    Regras causais:
    - Se hora_fim < hora_inicio (travessia da meia-noite), soma +1 dia em ts_fim.
    - Se ts_fim estiver ausente/inválido e ts_inicio for válido, define
      ts_fim = min(ts_inicio + impute_hours, 23:59 do próprio dia) e ts_fim_imputed = True.
    """
    ts_inicio = _build_timestamp(day, hora_inicio)
    ts_fim = _build_timestamp(day, hora_fim)
    ts_fim_imputed = False

    if ts_inicio is not None and ts_fim is not None:
        if ts_fim < ts_inicio:
            ts_fim = ts_fim + timedelta(days=1)
    elif ts_inicio is not None and ts_fim is None:
        end_of_day = datetime(day.year, day.month, day.day, 23, 59)
        ts_fim = min(ts_inicio + timedelta(hours=impute_hours), end_of_day)
        ts_fim_imputed = True

    return ts_inicio, ts_fim, ts_fim_imputed


class _CgespHTMLParser(HTMLParser):
    """Parser baseado apenas na stdlib html.parser para a página de alagamentos do CGE-SP."""

    def __init__(self, target_date: date, impute_hours: int = DEFAULT_IMPUTE_HOURS) -> None:
        super().__init__(convert_charrefs=True)
        self.target_date = target_date
        self.impute_hours = impute_hours
        self.events: List[Dict[str, Any]] = []

        self.current_zona: Optional[str] = None
        self.current_bairro: Optional[str] = None

        self._in_zona = False
        self._zona_buf: List[str] = []

        self._in_bairro = False
        self._bairro_buf: List[str] = []

        self._div_depth_in_ponto = 0
        self._current_event: Optional[Dict[str, Any]] = None

        self._li_mode: Optional[str] = None  # "local" | "details"
        self._li_buf: List[str] = []

    def _classes(self, attrs: List[Tuple[str, Optional[str]]]) -> set[str]:
        for k, v in attrs:
            if k == "class" and v:
                return set(v.lower().split())
        return set()

    def _attr(self, attrs: List[Tuple[str, Optional[str]]], name: str) -> Optional[str]:
        for k, v in attrs:
            if k == name:
                return v
        return None

    def handle_starttag(self, tag: str, attrs: List[Tuple[str, Optional[str]]]) -> None:
        tag = tag.lower()
        classes = self._classes(attrs)

        if tag == "h1" and "tit-bairros" in classes:
            self._in_zona = True
            self._zona_buf = []
            return

        if tag == "td" and "bairro" in classes:
            self._in_bairro = True
            self._bairro_buf = []
            return

        if tag == "div":
            if self._div_depth_in_ponto > 0:
                self._div_depth_in_ponto += 1
            elif "ponto-de-alagamento" in classes:
                self._div_depth_in_ponto = 1
                self._current_event = {
                    "data": self.target_date.isoformat(),
                    "zona": self.current_zona,
                    "bairro": self.current_bairro,
                    "via": None,
                    "sentido": None,
                    "referencia": None,
                    "hora_inicio": None,
                    "hora_fim": None,
                    "status_raw": None,
                    "is_intransitavel": False,
                    "is_ativo_pagina": False,
                    "ts_inicio": None,
                    "ts_fim": None,
                    "ts_fim_imputed": False,
                }
            return

        if self._current_event is not None:
            if tag == "li":
                status_match = classes & STATUS_CLASSES
                if status_match:
                    status_cls = next(iter(status_match))
                    title = _clean_text(self._attr(attrs, "title"))
                    self._current_event["status_raw"] = title or status_cls
                    self._current_event["is_intransitavel"] = "intransitavel" in status_cls
                    self._current_event["is_ativo_pagina"] = status_cls.startswith("ativo-")
                    self._li_mode = None
                elif "arial-descr-alag" in classes and "col-local" in classes:
                    self._li_mode = "local"
                    self._li_buf = []
                elif "arial-descr-alag" in classes:
                    self._li_mode = "details"
                    self._li_buf = []
                else:
                    self._li_mode = None
            elif tag == "br" and self._li_mode is not None:
                self._li_buf.append("\n")

    def handle_data(self, data: str) -> None:
        if self._in_zona:
            self._zona_buf.append(data)
        elif self._in_bairro:
            self._bairro_buf.append(data)
        elif self._li_mode is not None:
            self._li_buf.append(data)

    def handle_endtag(self, tag: str) -> None:
        tag = tag.lower()

        if tag == "h1" and self._in_zona:
            self._in_zona = False
            self.current_zona = _clean_text("".join(self._zona_buf))
            self._zona_buf = []
            return

        if tag == "td" and self._in_bairro:
            self._in_bairro = False
            self.current_bairro = _clean_text("".join(self._bairro_buf))
            self._bairro_buf = []
            return

        if tag == "li" and self._current_event is not None and self._li_mode is not None:
            lines = "".join(self._li_buf).split("\n")
            if self._li_mode == "local":
                hora_inicio, hora_fim, via = _parse_local_field(lines)
                ts_inicio, ts_fim, ts_fim_imputed = _build_event_timestamps(
                    self.target_date, hora_inicio, hora_fim, impute_hours=self.impute_hours
                )
                self._current_event["hora_inicio"] = hora_inicio
                self._current_event["hora_fim"] = hora_fim
                self._current_event["via"] = via
                self._current_event["ts_inicio"] = ts_inicio
                self._current_event["ts_fim"] = ts_fim
                self._current_event["ts_fim_imputed"] = ts_fim_imputed
            elif self._li_mode == "details":
                sentido, referencia = _parse_details_field(lines)
                self._current_event["sentido"] = sentido
                self._current_event["referencia"] = referencia
            self._li_mode = None
            self._li_buf = []
            return

        if tag == "div" and self._div_depth_in_ponto > 0:
            self._div_depth_in_ponto -= 1
            if self._div_depth_in_ponto == 0 and self._current_event is not None:
                self.events.append(self._current_event)
                self._current_event = None


def parse_cgesp_html(
    html: str,
    target_date: date,
    impute_hours: int = DEFAULT_IMPUTE_HOURS,
) -> List[Dict[str, Any]]:
    """Extrai todos os registros de alagamento de uma página HTML do CGE-SP."""
    parser = _CgespHTMLParser(target_date=target_date, impute_hours=impute_hours)
    parser.feed(html)
    parser.close()
    return parser.events


def fetch_cgesp_day(
    day: date,
    raw_dir: Path = DEFAULT_RAW_DIR,
    overwrite: bool = False,
    delay_seconds: float = DEFAULT_DELAY_SECONDS,
    timeout: int = DEFAULT_TIMEOUT,
    max_retries: int = DEFAULT_MAX_RETRIES,
) -> Tuple[date, bool, str]:
    """
    Baixa e faz cache atômico em disco do HTML de um dia do CGE-SP.

    Retorna (data, sucesso, status) onde status ∈ {'cached', 'fetched', 'failed: ...'}.
    """
    out_path = _cache_path(day, raw_dir)

    if not overwrite and out_path.exists():
        try:
            existing = out_path.read_text(encoding="utf-8")
            if is_valid_cgesp_html(existing):
                return (day, True, "cached")
            logger.warning(f"[{day}] Cache inválido/truncado detectado; rebaixando.")
        except OSError as exc:
            logger.warning(f"[{day}] Erro ao ler cache {out_path}: {exc}; rebaixando.")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    params = {"dataBusca": day.strftime("%d/%m/%Y"), "enviaBusca": "Buscar"}
    session = _get_session()

    last_error = "unknown"
    global _RATE_LIMIT_UNTIL
    for attempt in range(1, max_retries + 1):
        with _RATE_LIMIT_LOCK:
            wait_for = _RATE_LIMIT_UNTIL - time.monotonic()
        if wait_for > 0:
            time.sleep(wait_for)

        try:
            resp = session.get(CGESP_URL, params=params, timeout=timeout)
            if resp.status_code in (403, 429) or 500 <= resp.status_code < 600:
                last_error = f"HTTP {resp.status_code}"
                if resp.status_code == 403:
                    backoff = min(30.0 * attempt, 120.0)
                    with _RATE_LIMIT_LOCK:
                        _RATE_LIMIT_UNTIL = max(_RATE_LIMIT_UNTIL, time.monotonic() + backoff)
                else:
                    backoff = max(delay_seconds, 1.0) * (2 ** (attempt - 1))
                logger.warning(
                    f"[{day}] {last_error} (tentativa {attempt}/{max_retries}); "
                    f"aguardando {backoff:.1f}s..."
                )
                time.sleep(backoff)
                continue

            resp.raise_for_status()
            resp.encoding = "utf-8"
            html = resp.text

            if not is_valid_cgesp_html(html):
                last_error = f"HTML inválido/incompleto (len={len(html)})"
                backoff = max(delay_seconds, 1.0) * (2 ** (attempt - 1))
                logger.warning(
                    f"[{day}] {last_error} (tentativa {attempt}/{max_retries}); "
                    f"aguardando {backoff:.1f}s..."
                )
                time.sleep(backoff)
                continue

            # Escrita atômica via arquivo .tmp + os.replace
            tmp_path = out_path.with_suffix(".html.tmp")
            tmp_path.write_text(html, encoding="utf-8")
            os.replace(tmp_path, out_path)

            if delay_seconds > 0:
                time.sleep(delay_seconds)
            return (day, True, "fetched")

        except requests.RequestException as exc:
            last_error = str(exc)
            if attempt < max_retries:
                backoff = max(delay_seconds, 1.0) * (2 ** (attempt - 1))
                logger.warning(
                    f"[{day}] Erro de rede (tentativa {attempt}/{max_retries}): {exc}; "
                    f"aguardando {backoff:.1f}s..."
                )
                time.sleep(backoff)

    logger.error(f"[{day}] Falha definitiva após {max_retries} tentativas: {last_error}")
    return (day, False, f"failed: {last_error}")


def scrape_cgesp_range(
    start_date: date,
    end_date: date,
    raw_dir: Path = DEFAULT_RAW_DIR,
    max_workers: int = DEFAULT_WORKERS,
    delay_seconds: float = DEFAULT_DELAY_SECONDS,
    overwrite: bool = False,
    timeout: int = DEFAULT_TIMEOUT,
    max_retries: int = DEFAULT_MAX_RETRIES,
    log_every: int = 100,
) -> Tuple[int, int, List[date]]:
    """
    Executa coleta educada e retomável do CGE-SP no intervalo [start_date, end_date].

    Retorna (n_fetched, n_cached, failed_dates).
    """
    days = iter_dates(start_date, end_date)
    total = len(days)
    logger.info(
        f"Iniciando coleta CGE-SP: {start_date} a {end_date} ({total} dias) | "
        f"workers={max_workers}, delay={delay_seconds}s, overwrite={overwrite}"
    )

    n_fetched = 0
    n_cached = 0
    failed_dates: List[date] = []
    completed = 0
    t0 = time.monotonic()

    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {
            executor.submit(
                fetch_cgesp_day,
                day=d,
                raw_dir=raw_dir,
                overwrite=overwrite,
                delay_seconds=delay_seconds,
                timeout=timeout,
                max_retries=max_retries,
            ): d
            for d in days
        }
        for future in concurrent.futures.as_completed(futures):
            day, ok, status = future.result()
            completed += 1
            if ok:
                if status == "fetched":
                    n_fetched += 1
                else:
                    n_cached += 1
            else:
                failed_dates.append(day)

            if completed % log_every == 0 or completed == total:
                elapsed = time.monotonic() - t0
                rate = completed / elapsed if elapsed > 0 else 0.0
                logger.info(
                    f"Progresso CGE-SP: {completed}/{total} dias "
                    f"(fetched={n_fetched}, cached={n_cached}, failed={len(failed_dates)}) "
                    f"| {elapsed:.1f}s ({rate:.2f} dias/s)"
                )

    failed_dates.sort()
    return n_fetched, n_cached, failed_dates


def build_cgesp_parquet(
    start_date: date,
    end_date: date,
    raw_dir: Path = DEFAULT_RAW_DIR,
    output_path: Path = DEFAULT_OUTPUT_PARQUET,
    impute_hours: int = DEFAULT_IMPUTE_HOURS,
) -> pd.DataFrame:
    """
    Lê os HTMLs cacheados em raw_dir, faz o parse completo e salva o Parquet consolidado.
    """
    days = iter_dates(start_date, end_date)
    all_events: List[Dict[str, Any]] = []
    missing_files: List[date] = []
    mismatches: List[Tuple[date, int, int]] = []

    for d in days:
        path = _cache_path(d, raw_dir)
        if not path.exists():
            missing_files.append(d)
            continue
        html = path.read_text(encoding="utf-8")
        events = parse_cgesp_html(html, target_date=d, impute_hours=impute_hours)
        summary_total = parse_summary_total(html)
        if summary_total is not None and len(events) != summary_total:
            mismatches.append((d, len(events), summary_total))
        all_events.extend(events)

    if missing_files:
        logger.warning(f"Arquivos HTML ausentes no cache: {len(missing_files)} dias.")
    if mismatches:
        logger.warning(
            f"Divergências parser vs resumo em {len(mismatches)} dias "
            f"(ex.: {mismatches[:5]})"
        )
    else:
        logger.info("Validação parser vs resumo: 100% consistente em todos os dias cacheados.")

    if all_events:
        df = pd.DataFrame(all_events, columns=OUTPUT_COLUMNS)
    else:
        df = pd.DataFrame(columns=OUTPUT_COLUMNS)

    # Tipagem explícita (America/Sao_Paulo local naive em datetime64[us])
    for col in ("data", "zona", "bairro", "via", "sentido", "referencia", "hora_inicio", "hora_fim", "status_raw"):
        df[col] = df[col].astype("string")
    for col in ("is_intransitavel", "is_ativo_pagina", "ts_fim_imputed"):
        df[col] = df[col].astype("bool")
    df["ts_inicio"] = pd.to_datetime(df["ts_inicio"], errors="coerce").astype("datetime64[us]")
    df["ts_fim"] = pd.to_datetime(df["ts_fim"], errors="coerce").astype("datetime64[us]")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(output_path, index=False)

    n = len(df)
    n_miss_ini = int(df["ts_inicio"].isna().sum())
    n_miss_fim = int(df["ts_fim"].isna().sum())
    n_imputed = int(df["ts_fim_imputed"].sum())
    n_overnight = int(((df["ts_inicio"].notna()) & (df["ts_fim"].notna()) & (df["ts_fim"].dt.date > df["ts_inicio"].dt.date)).sum())
    pct = lambda c: (100.0 * c / n) if n else 0.0

    logger.info(
        f"Parquet salvo em {output_path} | shape={df.shape} | "
        f"missing ts_inicio={n_miss_ini} ({pct(n_miss_ini):.2f}%) | "
        f"missing ts_fim={n_miss_fim} ({pct(n_miss_fim):.2f}%) | "
        f"ts_fim_imputed={n_imputed} ({pct(n_imputed):.2f}%) | "
        f"overnight={n_overnight}"
    )
    return df


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Coleta e parse histórico de alagamentos CGE-SP.")
    parser.add_argument("--start-date", default=DEFAULT_START_DATE, help="Data inicial (YYYY-MM-DD)")
    parser.add_argument("--end-date", default=DEFAULT_END_DATE, help="Data final (YYYY-MM-DD)")
    parser.add_argument("--workers", type=int, default=DEFAULT_WORKERS, help="Número de threads")
    parser.add_argument("--delay", type=float, default=DEFAULT_DELAY_SECONDS, help="Sleep (s) entre requisições por worker")
    parser.add_argument("--max-retries", type=int, default=DEFAULT_MAX_RETRIES, help="Tentativas por dia")
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR, help="Diretório de cache HTML")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PARQUET, help="Caminho do Parquet final")
    parser.add_argument("--overwrite", action="store_true", help="Rebaixar mesmo se já houver cache válido")
    parser.add_argument("--parse-only", action="store_true", help="Apenas gerar o Parquet a partir do cache")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    start_date = date.fromisoformat(args.start_date)
    end_date = date.fromisoformat(args.end_date)

    if not args.parse_only:
        n_fetched, n_cached, failed = scrape_cgesp_range(
            start_date=start_date,
            end_date=end_date,
            raw_dir=args.raw_dir,
            max_workers=args.workers,
            delay_seconds=args.delay,
            overwrite=args.overwrite,
            max_retries=args.max_retries,
        )
        logger.info(
            f"Resumo download: fetched={n_fetched}, cached={n_cached}, failed={len(failed)}"
        )
        if failed:
            logger.error(f"Datas com falha: {[d.isoformat() for d in failed]}")

    build_cgesp_parquet(
        start_date=start_date,
        end_date=end_date,
        raw_dir=args.raw_dir,
        output_path=args.output,
    )


if __name__ == "__main__":
    main()
