import logging
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import geopandas as gpd
import requests

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

# Mapeamento das camadas fundamentais do GeoSampa para o FluxoSP
GEOSAMPA_WFS_BASE = "https://wfs.geosampa.prefeitura.sp.gov.br/geoserver/geoportal/wfs"
DEFAULT_SOURCE_CRS = "EPSG:31983"
DEFAULT_PAGE_SIZE = 10000
DEFAULT_TIMEOUT = 60
DEFAULT_MAX_RETRIES = 3

ACTIVE_CORRIDOR_STATUS_COL = "dc_tipo_status_corredor_onibus"
ACTIVE_CORRIDOR_STATUS_VALUE = "Em Operação"

LAYERS_CONFIG: Dict[str, Dict[str, str]] = {
    # 1. Mobilidade e Transporte Público
    "corredores_onibus": {
        "type_name": "geoportal:corredor_onibus",
        "description": "Traçado dos corredores exclusivos de ônibus municipais (SPTrans)",
        "output_name": "corredores_onibus.geojson",
        # Inclui status não operacionais ("Futuro", "Em Implantação") além de "Em Operação".
        # Use filter_active_corridors(gdf) ou only_active_corridors=True para filtrar ativos.
        "warning": (
            "Inclui corredores com status não ativo ('Futuro', 'Em Implantação') "
            "além de 'Em Operação'. Use only_active_corridors=True ou "
            "filter_active_corridors(gdf) para modelagem da malha operacional."
        ),
    },
    "faixas_onibus": {
        "type_name": "geoportal:faixa_onibus",
        "description": "Faixas exclusivas de ônibus à direita",
        "output_name": "faixas_onibus.geojson",
    },
    "terminais_onibus": {
        "type_name": "geoportal:terminal_onibus",
        "description": "Terminais urbanos de ônibus municipais",
        "output_name": "terminais_onibus.geojson",
    },

    # 2. Sistema Viário CET
    "classificacao_viaria_cet": {
        "type_name": "geoportal:classificacao_viaria_cet",
        "description": "Classificação funcional das vias (Expressa, Arterial, Coletora)",
        "output_name": "classificacao_viaria_cet.geojson",
    },

    # 3. Drenagem e Alagamentos (Choques Climáticos - H3)
    # ATENÇÃO: risco_ocorrencia_alagamento contém apenas ocorrências de 2026!
    # NÃO cruzar estaticamente com dados de treino 2019–2023 (risco de vazamento temporal).
    # Utilizar os registros históricos do CGE-SP (2019–2023) para treino/validação.
    "pontos_alagamento": {
        "type_name": "geoportal:risco_ocorrencia_alagamento",
        "description": "Pontos com histórico de ocorrência de alagamento",
        "output_name": "pontos_alagamento.geojson",
        "warning": (
            "RISCO DE VAZAMENTO TEMPORAL: a camada geoportal:risco_ocorrencia_alagamento "
            "contém apenas ocorrências de 2026 e NÃO deve ser cruzada estaticamente "
            "com dados de treino de 2019–2023. Use os dados do CGE-SP (2019–2023)."
        ),
    },

    # 4. Divisão Administrativa
    "subprefeituras": {
        "type_name": "geoportal:subprefeitura",
        "description": "Limites das 32 subprefeituras de São Paulo",
        "output_name": "subprefeituras.geojson",
    },
}


DEFAULT_OUTPUT_DIR = ROOT_DIR / "data" / "external" / "geosampa"


def filter_active_corridors(gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """Filtra corredores de ônibus mantendo apenas aqueles com status 'Em Operação'."""
    if ACTIVE_CORRIDOR_STATUS_COL not in gdf.columns:
        logger.warning(
            f"Coluna '{ACTIVE_CORRIDOR_STATUS_COL}' ausente; retornando GeoDataFrame sem filtro."
        )
        return gdf.copy()
    mask = gdf[ACTIVE_CORRIDOR_STATUS_COL].astype(str).str.strip() == ACTIVE_CORRIDOR_STATUS_VALUE
    return gdf.loc[mask].copy()


def _extract_source_crs(payload: Dict[str, Any]) -> str:
    """Extrai o CRS declarado no GeoJSON retornado pelo GeoServer (fallback EPSG:31983)."""
    crs_obj = payload.get("crs")
    if isinstance(crs_obj, dict):
        props = crs_obj.get("properties")
        if isinstance(props, dict) and props.get("name"):
            return str(props["name"])
    return DEFAULT_SOURCE_CRS


def _fetch_wfs_features(
    type_name: str,
    page_size: int = DEFAULT_PAGE_SIZE,
    timeout: int = DEFAULT_TIMEOUT,
    max_retries: int = DEFAULT_MAX_RETRIES,
    session: Optional[requests.Session] = None,
) -> Tuple[List[Dict[str, Any]], str, Optional[int]]:
    """
    Baixa todas as feições de uma camada via WFS 2.0.0 com paginação (startIndex/count).

    Retorna (features_deduplicadas, source_crs, number_matched).
    """
    if page_size <= 0:
        raise ValueError(f"page_size deve ser positivo, recebido: {page_size}")

    owns_session = session is None
    http = session if session is not None else requests.Session()
    all_features: List[Dict[str, Any]] = []
    seen_ids = set()
    duplicate_count = 0
    source_crs: Optional[str] = None
    number_matched: Optional[int] = None
    start_index = 0

    try:
        while True:
            params = {
                "service": "WFS",
                "version": "2.0.0",
                "request": "GetFeature",
                "typeNames": type_name,
                "outputFormat": "application/json",
                "startIndex": start_index,
                "count": page_size,
            }

            payload: Optional[Dict[str, Any]] = None
            last_err: Optional[Exception] = None
            for attempt in range(1, max_retries + 1):
                try:
                    resp = http.get(GEOSAMPA_WFS_BASE, params=params, timeout=timeout)
                    resp.raise_for_status()
                    payload = resp.json()
                    break
                except (requests.RequestException, ValueError) as exc:
                    last_err = exc
                    if attempt < max_retries:
                        wait_s = min(2 ** (attempt - 1), 8)
                        logger.warning(
                            f"Tentativa {attempt}/{max_retries} falhou para {type_name} "
                            f"(startIndex={start_index}): {exc}. Repetindo em {wait_s}s..."
                        )
                        time.sleep(wait_s)

            if payload is None:
                raise RuntimeError(
                    f"Falha ao baixar {type_name} (startIndex={start_index}) "
                    f"após {max_retries} tentativas: {last_err}"
                )

            if source_crs is None:
                source_crs = _extract_source_crs(payload)

            raw_matched = payload.get("numberMatched")
            if number_matched is None and isinstance(raw_matched, int) and not isinstance(raw_matched, bool):
                number_matched = raw_matched

            batch = payload.get("features") or []
            if not batch:
                break

            new_in_batch = 0
            all_have_ids = True
            for feat in batch:
                feat_id = feat.get("id")
                if feat_id is None:
                    all_have_ids = False
                elif feat_id in seen_ids:
                    duplicate_count += 1
                    continue
                else:
                    seen_ids.add(feat_id)
                all_features.append(feat)
                new_in_batch += 1

            if new_in_batch == 0 and all_have_ids:
                logger.warning(
                    f"Nenhuma feição nova retornada em {type_name} (startIndex={start_index}); "
                    "servidor pode estar ignorando startIndex. Interrompendo paginação."
                )
                break

            logger.info(
                f"Página WFS 2.0.0 [{type_name}] startIndex={start_index}: "
                f"{len(batch)} recebidas (acumulado único: {len(all_features)}"
                + (f" / numberMatched={number_matched}" if number_matched is not None else "")
                + ")"
            )

            start_index += len(batch)
            if len(batch) < page_size:
                break
            if number_matched is not None and start_index >= number_matched:
                break
    finally:
        if owns_session:
            http.close()

    if duplicate_count > 0:
        logger.warning(
            f"{duplicate_count} feição(ões) duplicada(s) ignorada(s) em {type_name} durante a paginação."
        )

    if number_matched is not None:
        if len(all_features) != number_matched:
            logger.warning(
                f"Contagem incompleta em {type_name}: coletadas {len(all_features)} feições, "
                f"mas numberMatched={number_matched}."
            )
        else:
            logger.info(
                f"Completude verificada em {type_name}: {len(all_features)}/{number_matched} feições."
            )
    else:
        logger.info(f"Total coletado em {type_name}: {len(all_features)} feições (numberMatched ausente).")

    return all_features, (source_crs or DEFAULT_SOURCE_CRS), number_matched


def _log_layer_metadata(layer_key: str, gdf: gpd.GeoDataFrame) -> None:
    """Registra metadados e alertas específicos de qualidade/vazamento por camada."""
    if layer_key == "pontos_alagamento":
        date_info = ""
        if "dt_ocorrencia" in gdf.columns and not gdf["dt_ocorrencia"].dropna().empty:
            dates = gdf["dt_ocorrencia"].dropna()
            date_info = f" (dt_ocorrencia: min={dates.min()} | max={dates.max()})"
        logger.warning(
            f"[{layer_key}] RISCO DE VAZAMENTO TEMPORAL{date_info}: a camada "
            "geoportal:risco_ocorrencia_alagamento contém apenas ocorrências de 2026 e NÃO deve "
            "ser cruzada estaticamente com dados de treino de 2019–2023. Use os dados do CGE-SP (2019–2023)."
        )
    elif layer_key == "corredores_onibus":
        if ACTIVE_CORRIDOR_STATUS_COL in gdf.columns:
            counts = gdf[ACTIVE_CORRIDOR_STATUS_COL].value_counts(dropna=False).to_dict()
            logger.info(f"[{layer_key}] Distribuição de '{ACTIVE_CORRIDOR_STATUS_COL}': {counts}")


def download_geosampa_layer(
    layer_key: str,
    output_dir: Optional[Path | str] = None,
    target_crs: str = "EPSG:4326",
    page_size: int = DEFAULT_PAGE_SIZE,
    timeout: int = DEFAULT_TIMEOUT,
    max_retries: int = DEFAULT_MAX_RETRIES,
    only_active_corridors: bool = False,
    session: Optional[requests.Session] = None,
) -> Optional[Path]:
    """
    Baixa uma camada geográfica do GeoSampa via WFS 2.0.0 paginado e salva em GeoJSON.
    """
    if layer_key not in LAYERS_CONFIG:
        raise ValueError(f"Camada '{layer_key}' desconhecida. Opções: {list(LAYERS_CONFIG.keys())}")

    cfg = LAYERS_CONFIG[layer_key]
    out_dir = Path(output_dir) if output_dir is not None else DEFAULT_OUTPUT_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / cfg["output_name"]

    logger.info(f"Baixando camada '{layer_key}' ({cfg['description']}) via WFS 2.0.0...")
    if cfg.get("warning") and layer_key != "pontos_alagamento":
        logger.warning(f"[{layer_key}] {cfg['warning']}")

    try:
        features, source_crs, _ = _fetch_wfs_features(
            type_name=cfg["type_name"],
            page_size=page_size,
            timeout=timeout,
            max_retries=max_retries,
            session=session,
        )
        if not features:
            logger.warning(f"Nenhuma feição retornada para '{layer_key}'. Arquivo não gravado.")
            return None

        gdf = gpd.GeoDataFrame.from_features(features, crs=source_crs)
        _log_layer_metadata(layer_key, gdf)

        if layer_key == "corredores_onibus" and only_active_corridors:
            before = len(gdf)
            gdf = filter_active_corridors(gdf)
            logger.info(
                f"[{layer_key}] Filtrado para '{ACTIVE_CORRIDOR_STATUS_VALUE}': "
                f"{len(gdf)}/{before} feições mantidas."
            )

        if gdf.crs is None:
            gdf = gdf.set_crs(source_crs)
        if str(gdf.crs) != str(target_crs):
            gdf = gdf.to_crs(target_crs)

        gdf.to_file(out_file, driver="GeoJSON")
        logger.info(f"Salvo com sucesso: {out_file} ({len(gdf)} feições, CRS={gdf.crs})")
        return out_file
    except Exception as e:
        logger.error(f"Erro ao baixar {layer_key}: {e}")
        return None


def download_all_geosampa_layers(
    output_dir: Optional[Path | str] = None,
    target_crs: str = "EPSG:4326",
    page_size: int = DEFAULT_PAGE_SIZE,
    timeout: int = DEFAULT_TIMEOUT,
    only_active_corridors: bool = False,
):
    """Baixa todas as camadas essenciais do GeoSampa configuradas."""
    logger.info("Iniciando download de todas as camadas do GeoSampa para o FluxoSP...")
    with requests.Session() as session:
        for key in LAYERS_CONFIG:
            download_geosampa_layer(
                key,
                output_dir=output_dir,
                target_crs=target_crs,
                page_size=page_size,
                timeout=timeout,
                only_active_corridors=only_active_corridors,
                session=session,
            )


if __name__ == "__main__":
    download_all_geosampa_layers()
