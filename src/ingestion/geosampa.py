import os
import sys
import logging
from pathlib import Path
from typing import Dict, Optional
import geopandas as gpd

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

# Mapeamento das camadas fundamentais do GeoSampa para o FluxoSP
GEOSAMPA_WFS_BASE = "https://wfs.geosampa.prefeitura.sp.gov.br/geoserver/geoportal/wfs"

LAYERS_CONFIG = {
    # 1. Mobilidade e Transporte Público
    "corredores_onibus": {
        "type_name": "geoportal:corredor_onibus",
        "description": "Traçado dos corredores exclusivos de ônibus municipais (SPTrans)",
        "output_name": "corredores_onibus.geojson"
    },
    "faixas_onibus": {
        "type_name": "geoportal:faixa_onibus",
        "description": "Faixas exclusivas de ônibus à direita",
        "output_name": "faixas_onibus.geojson"
    },
    "terminais_onibus": {
        "type_name": "geoportal:terminal_onibus",
        "description": "Terminais urbanos de ônibus municipais",
        "output_name": "terminais_onibus.geojson"
    },
    
    # 2. Sistema Viário CET
    "classificacao_viaria_cet": {
        "type_name": "geoportal:classificacao_viaria_cet",
        "description": "Classificação funcional das vias (Expressa, Arterial, Coletora)",
        "output_name": "classificacao_viaria_cet.geojson"
    },
    
    # 3. Drenagem e Alagamentos (Choques Climáticos - H3)
    "pontos_alagamento": {
        "type_name": "geoportal:risco_ocorrencia_alagamento",
        "description": "Pontos com histórico de ocorrência de alagamento",
        "output_name": "pontos_alagamento.geojson"
    },
    
    # 4. Divisão Administrativa
    "subprefeituras": {
        "type_name": "geoportal:subprefeitura",
        "description": "Limites das 32 subprefeituras de São Paulo",
        "output_name": "subprefeituras.geojson"
    }
}


DEFAULT_OUTPUT_DIR = ROOT_DIR / "data" / "external" / "geosampa"


def download_geosampa_layer(
    layer_key: str,
    output_dir: Optional[Path | str] = None,
    target_crs: str = "EPSG:4326"
) -> Optional[Path]:
    """
    Baixa uma camada geográfica do GeoSampa via WFS e salva em GeoJSON projetado em WGS84.
    """
    if layer_key not in LAYERS_CONFIG:
        raise ValueError(f"Camada '{layer_key}' desconhecida. Opções: {list(LAYERS_CONFIG.keys())}")

    cfg = LAYERS_CONFIG[layer_key]
    out_dir = Path(output_dir) if output_dir is not None else DEFAULT_OUTPUT_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / cfg["output_name"]

    url = (
        f"{GEOSAMPA_WFS_BASE}"
        f"?service=WFS&version=1.0.0&request=GetFeature"
        f"&typeName={cfg['type_name']}&outputFormat=application/json"
    )

    logger.info(f"Baixando camada '{layer_key}' ({cfg['description']})...")
    try:
        gdf = gpd.read_file(url)
        if gdf.crs != target_crs:
            gdf = gdf.to_crs(target_crs)
        
        gdf.to_file(out_file, driver="GeoJSON")
        logger.info(f"Salvo com sucesso: {out_file} ({len(gdf)} feições)")
        return out_file
    except Exception as e:
        logger.error(f"Erro ao baixar {layer_key}: {e}")
        return None


def download_all_geosampa_layers(output_dir: Optional[Path | str] = None):
    """Baixa todas as camadas essenciais do GeoSampa configuradas."""
    logger.info("Iniciando download de todas as camadas do GeoSampa para o FluxoSP...")
    for key in LAYERS_CONFIG:
        download_geosampa_layer(key, output_dir=output_dir)


if __name__ == "__main__":
    download_all_geosampa_layers()
