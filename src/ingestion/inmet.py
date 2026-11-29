import logging
import sys
import tempfile
import zipfile
from pathlib import Path
from typing import Iterable, Optional
import requests

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

INMET_HISTORICAL_BASE_URL = "https://portal.inmet.gov.br/uploads/dadoshistoricos"
DEFAULT_OUTPUT_DIR = ROOT_DIR / "data" / "raw" / "inmet"
DEFAULT_START_YEAR = 2015
DEFAULT_END_YEAR = 2026

REQUEST_HEADERS = {
    "User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
}


def _matches_filter(filename: str, state: str, stations: Optional[Iterable[str]]) -> bool:
    """Verifica se o arquivo CSV dentro do ZIP corresponde ao estado e estações desejados."""
    upper_name = Path(filename).name.upper()
    if not upper_name.endswith(".CSV"):
        return False
    if f"_{state.upper()}_" not in upper_name:
        return False
    if stations is not None:
        return any(f"_{st.upper()}_" in upper_name for st in stations)
    return True


def download_inmet_year(
    year: int,
    output_dir: Optional[Path | str] = None,
    state: str = "SP",
    stations: Optional[Iterable[str]] = None,
    overwrite: bool = False,
    timeout: int = 120,
) -> int:
    """
    Baixa o pacote anual do INMET para o ano informado, extrai os CSVs filtrados
    para data/raw/inmet/<ano>/ e descarta o arquivo .zip temporário.

    Retorna a quantidade de arquivos extraídos.
    """
    out_base = Path(output_dir) if output_dir is not None else DEFAULT_OUTPUT_DIR
    year_dir = out_base / str(year)

    if year_dir.exists() and any(year_dir.glob("*.CSV")) and not overwrite:
        existing = len(list(year_dir.glob("*.CSV")))
        logger.info(f"[{year}] Já existem {existing} CSVs em {year_dir}. Pulando.")
        return existing

    url = f"{INMET_HISTORICAL_BASE_URL}/{year}.zip"
    logger.info(f"[{year}] Baixando {url}...")

    try:
        with requests.get(url, headers=REQUEST_HEADERS, stream=True, timeout=timeout) as resp:
            if resp.status_code == 404:
                logger.warning(f"[{year}] Arquivo ainda não disponível (HTTP 404).")
                return 0
            resp.raise_for_status()

            with tempfile.NamedTemporaryFile(suffix=f"_{year}.zip") as tmp_zip:
                for chunk in resp.iter_content(chunk_size=1024 * 1024):
                    if chunk:
                        tmp_zip.write(chunk)
                tmp_zip.flush()

                year_dir.mkdir(parents=True, exist_ok=True)
                extracted = 0
                with zipfile.ZipFile(tmp_zip.name, "r") as zf:
                    for member in zf.infolist():
                        if member.is_dir():
                            continue
                        if _matches_filter(member.filename, state=state, stations=stations):
                            target_path = year_dir / Path(member.filename).name
                            with zf.open(member) as src, open(target_path, "wb") as dst:
                                dst.write(src.read())
                            extracted += 1

                logger.info(f"[{year}] Extraídos {extracted} arquivos ({state}) em {year_dir}")
                return extracted
    except requests.RequestException as e:
        logger.error(f"[{year}] Erro ao baixar dados do INMET: {e}")
        return 0
    except zipfile.BadZipFile as e:
        logger.error(f"[{year}] Arquivo ZIP inválido ou corrompido: {e}")
        return 0


def download_inmet_range(
    start_year: int = DEFAULT_START_YEAR,
    end_year: int = DEFAULT_END_YEAR,
    output_dir: Optional[Path | str] = None,
    state: str = "SP",
    stations: Optional[Iterable[str]] = None,
    overwrite: bool = False,
) -> int:
    """Baixa todos os anos do intervalo [start_year, end_year] para o estado/estações configurados."""
    logger.info(f"Iniciando download INMET ({start_year}-{end_year}) | estado={state}...")
    total = 0
    for year in range(start_year, end_year + 1):
        total += download_inmet_year(
            year=year,
            output_dir=output_dir,
            state=state,
            stations=stations,
            overwrite=overwrite,
        )
    logger.info(f"Download INMET finalizado. Total de arquivos disponíveis: {total}")
    return total


if __name__ == "__main__":
    download_inmet_range()
