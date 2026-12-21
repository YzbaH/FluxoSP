"""
Mapeamento espacial dos corredores CET (Top-60), enriquecimento geográfico
(H3 res=8, corredores de ônibus ativos, estação INMET mais próxima, helpers CGE-SP)
e construção do grafo direcionado de adjacência entre corredores.

Atenção:
- NÃO utiliza `pontos_alagamento.geojson` (ocorrências exclusivas de 2026).
- Corredores de ônibus são filtrados estritamente via `filter_active_corridors`
  ("Em Operação" apenas).
"""

import json
import logging
import re
import sys
import unicodedata
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

import geopandas as gpd
import numpy as np
import pandas as pd
from shapely.geometry import LineString, MultiLineString, Point
from shapely.geometry.base import BaseGeometry
from shapely.ops import transform, unary_union
from pyproj import Transformer

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.features.spatial_grid import (
    DEFAULT_H3_RESOLUTION,
    add_h3_index,
    get_h3_neighbors,
)
from src.ingestion.geosampa import filter_active_corridors

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

# Caminhos padrão do projeto
DEFAULT_SUMMARY_PATH = ROOT_DIR / "data" / "processed" / "cet_corridors_summary.parquet"
DEFAULT_VIARIA_PATH = ROOT_DIR / "data" / "external" / "geosampa" / "classificacao_viaria_cet.geojson"
DEFAULT_BUS_CORRIDORS_PATH = ROOT_DIR / "data" / "external" / "geosampa" / "corredores_onibus.geojson"
DEFAULT_INMET_PATH = ROOT_DIR / "data" / "processed" / "inmet_sp_capital.parquet"

DEFAULT_MAPPING_OUT = ROOT_DIR / "data" / "processed" / "corridor_mapping.parquet"
DEFAULT_GEOM_OUT = ROOT_DIR / "data" / "processed" / "corridor_geometries.geojson"
DEFAULT_ADJ_OUT = ROOT_DIR / "data" / "processed" / "corridor_adjacency.parquet"

CRS_WGS84 = "EPSG:4326"
CRS_UTM_SP = "EPSG:31983"  # SIRGAS 2000 / UTM zone 23S

PRIMARY_ROAD_CLASSES: Set[str] = {"VTR", "Arterial", "Coletora", "Rodovia"}

SAMPLE_STEP_M = 200.0
BUS_BUFFER_M = 50.0
BUS_MIN_OVERLAP_M = 300.0
BUS_MIN_OVERLAP_PCT = 10.0
BUS_NAME_MIN_OVERLAP_M = 100.0
SPATIAL_TRANSFER_MAX_DIST_M = 250.0
DIRECT_INTERSECTION_MAX_DIST_M = 30.0

# Mapeamento explícito CET `regiao_moda` -> CGE-SP `zona`
CET_REGION_TO_CGESP_ZONA: Dict[str, str] = {
    "CENTRO": "Centro",
    "LESTE": "Zona Leste",
    "OESTE": "Zona Oeste",
    "NORTE": "Zona Norte",
    "SUL": "Zona Sul",
}

# Pares de corredores paralelos que compartilham a mesma via física no mesmo sentido
PARALLEL_CORRIDOR_GROUPS: Dict[str, str] = {
    "MARGINAL TIETÊ": "MARGINAL_TIETE_GROUP",
    "MARGINAL TIETÊ - PISTA CENTRAL": "MARGINAL_TIETE_GROUP",
    "RADIAL LESTE - DEC BR": "RADIAL_LESTE_GROUP",
    "RADIAL LESTE - DEC MO": "RADIAL_LESTE_GROUP",
}

# Dicionário canônico: nome CET normalizado -> lista de `nm_logradouro_completo` normalizados no GeoSampa
CORRIDOR_ALIAS_MAP: Dict[str, List[str]] = {
    "MARGINAL TIETE": [
        "AV OTAVIANO ALVES DE LIMA",
        "AV PRES CASTELO BRANCO",
        "AV MORVAN DIAS DE FIGUEIREDO",
        "AV EMB MACEDO SOARES",
        "AV ASSIS CHATEAUBRIAND",
        "AV CDSSA ELISABETH DE ROBIANO",
    ],
    "MARGINAL TIETE PISTA CENTRAL": [
        "AV OTAVIANO ALVES DE LIMA",
        "AV PRES CASTELO BRANCO",
        "AV MORVAN DIAS DE FIGUEIREDO",
        "AV EMB MACEDO SOARES",
        "AV ASSIS CHATEAUBRIAND",
        "AV CDSSA ELISABETH DE ROBIANO",
    ],
    "MARGINAL PINHEIROS": [
        "AV DAS NACOES UNIDAS",
        "AV MAGALHAES DE CASTRO",
        "AV MAJ SYLVIO DE MAGALHAES PADILHA",
        "AV ENG BILLINGS",
    ],
    "VINTE TRES R BERTA M GUIMARAES": [
        "AV VINTE E TRES DE MAIO",
        "AV RUBEM BERTA",
        "AV MOREIRA GUIMARAES",
    ],
    "VALE P MAIA TIRAD S DUMONT": [
        "TN PAPA JOAO PAULO II",
        "AV PRESTES MAIA",
        "AV TIRADENTES",
        "AV SANTOS DUMONT",
        "PTE SANTOS DUMONT",
    ],
    "RADIAL LESTE DEC BR": [
        "AV ALCANTARA MACHADO",
        "VD ALCANTARA MACHADO",
        "AV CD DE FRONTIN",
        "AV RADIAL LESTE OESTE",
        "R MELO FREIRE",
    ],
    "RADIAL LESTE DEC MO": [
        "AV ALCANTARA MACHADO",
        "VD ALCANTARA MACHADO",
        "AV CD DE FRONTIN",
        "AV RADIAL LESTE OESTE",
        "R MELO FREIRE",
    ],
    "LIGACAO LESTE OESTE": [
        "VEL PRES JOAO GOULART",
        "AV RADIAL LESTE OESTE",
        "VD JACEGUAI",
        "VD DONA PAULINA",
        "R AMARAL GURGEL",
    ],
    "ARICANDUVA, AV ELEV PT": [
        "AV ARICANDUVA",
        "PTE ARICANDUVA DR MIGUEL ARRAES",
    ],
    "SALIM FARAH MALUF, AV TATUAPE, PTE": [
        "AV SALIM FARAH MALUF",
        "PTE DO TATUAPE DEP RICARDO IZAR",
    ],
    "REBOUCAS EUSEBIO MATOSO, AV": [
        "AV REBOUCAS",
        "AV EUSEBIO MATOSO",
        "PTE EUSEBIO MATOSO",
    ],
    "EUSEBIO M FRANCISCO MORATO, AV PROF": [
        "AV EUSEBIO MATOSO",
        "PTE EUSEBIO MATOSO",
        "AV PROF FRANCISCO MORATO",
    ],
    "FRANCISCO MORATO, AV PROF": [
        "AV PROF FRANCISCO MORATO",
    ],
    "AYRTON SENNA I, TUNEL": [
        "CV AYRTON SENNA",
    ],
    "AYRTON SENNA II, TUNEL": [
        "CV AYRTON SENNA",
    ],
    "TRIB DE JUSTICA, TUNEL": [
        "CV TRIBUNAL DE JUSTICA DO E SP",
    ],
    "MAX FEFFER TUNEL (CIDADE JARDIM)": [
        "TN MAX FEFFER",
    ],
    "FERNANDO VIEIRA DE MELLO TUNEL(REBOUCAS)": [
        "TN JORN FERNANDO VIEIRA DE MELLO",
    ],
    "REPUBLICA DA ARMENIA, VD": [
        "VD REPUBLICA DA ARMENIA",
    ],
    "ATILIO FONTANA, PTE": [
        "PTE ATILIO FONTANA",
        "ALC ATILIO FONTANA",
    ],
    "ARY TORRES, ENG PTE": [
        "PTE ENG ARY TORRES",
        "AC ENG ARY TORRES",
    ],
    "CIDADE JARDIM EUROPA COLOMBIA": [
        "AV CIDADE JARDIM",
        "AV EUROPA",
        "R COLOMBIA",
    ],
    "PACAEMBU MJ NATANAEL ABRAAO RIBEIRO": [
        "AV PACAEMBU",
        "VD PACAEMBU",
        "R MAJ NATANAEL",
        "AV DR ABRAAO RIBEIRO",
    ],
    "LIMAO AV ORDEM E PROGRESSO, PTE": [
        "PTE DO LIMAO ADHEMAR FERREIRA DA SILVA",
        "AV ORDEM E PROGRESSO",
    ],
    "MORUMBI, AV E PTE": [
        "AV MORUMBI",
        "PTE MORUMBI CAIO POMPEU DE TOLEDO",
    ],
    "CRUZEIRO DO SUL, PT E AV": [
        "AV CRUZEIRO DO SUL",
        "PTE CRUZEIRO DO SUL JORN ARY SILVA",
    ],
    "BANDEIRANTES, AV DOS": [
        "AV DOS BANDEIRANTES",
    ],
    "WASHINGTON LUIS, AV": [
        "AV WASHINGTON LUIS",
    ],
    "INTERLAGOS, AV I": [
        "AV INTERLAGOS",
    ],
    "ESTADO, AV DO DEC CT": [
        "AV DO ESTADO",
    ],
    "PAULISTA, AV": [
        "AV PAULISTA",
    ],
    "LUIZ IGNACIO DE ANHAIA MELLO, AV PROF": [
        "AV PROF LUIZ IGNACIO ANHAIA MELLO",
    ],
    "JUSCELINO KUBITSCHEK, AV PRES": [
        "AV PRES JUSCELINO KUBITSCHEK",
    ],
    "ATLANTICA, AV": [
        "AV ATLANTICA",
    ],
    "RAPOSO TAVARES, VIA": [
        "VIA RAPOSO TAVARES",
    ],
    "ITAPECERICA, EST DE": [
        "ES DE ITAPECERICA",
    ],
    "JOAO DIAS, AV": [
        "AV JOAO DIAS",
    ],
    "GUARAPIRANGA, AV": [
        "AV GUARAPIRANGA",
    ],
    "NOVE DE JULHO, AV": [
        "AV NOVE DE JULHO",
        "VD NOVE DE JULHO",
    ],
    "CARLOS CALDEIRA FILHO, AV": [
        "AV CARLOS CALDEIRA FILHO",
    ],
    "FRANCISCO MATARAZZO, AV": [
        "AV FRANCISCO MATARAZZO",
    ],
    "EDGAR FACO, AV": [
        "AV GAL EDGAR FACO",
    ],
    "GUIDO CALOI, AV": [
        "AV GUIDO CALOI",
    ],
}

# Restrição de classe funcional específica para distinguir pista central/expressa
CORRIDOR_CLASS_OVERRIDE: Dict[str, Set[str]] = {
    "MARGINAL TIETE PISTA CENTRAL": {"VTR"},
}

STOPWORD_TOKENS: Set[str] = {
    "AV", "R", "VD", "PTE", "PT", "TN", "CV", "ES", "EST", "VIA", "RV", "VEL",
    "AL", "PC", "AC", "ALC", "RT", "VE", "DR", "PROF", "ENG", "PRES", "GEN",
    "GAL", "MAJ", "MJ", "EMB", "CD", "CDSSA", "JORN", "DEP", "DE", "DA", "DO",
    "DAS", "DOS", "E", "I", "II", "DEC", "BR", "MO", "CT", "O", "A", "SP",
    "ELEV", "TUNEL", "PISTA", "CENTRAL",
}

# Bounding box ampla da cidade de São Paulo para sanity checks
SP_LAT_MIN, SP_LAT_MAX = -24.05, -23.30
SP_LON_MIN, SP_LON_MAX = -46.90, -46.30


def normalize_text(value: object) -> str:
    """Normaliza string: maiúsculas, sem acentos, hífens/barras/pontos -> espaços."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return ""
    text = unicodedata.normalize("NFKD", str(value)).encode("ascii", "ignore").decode("ascii")
    text = text.upper()
    text = re.sub(r"[-/.]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def normalize_alias_key(value: object) -> str:
    """Normaliza chave de corredor CET preservando vírgulas removidas para lookup seguro."""
    return normalize_text(value).replace(",", "").strip()


# Normaliza as chaves do dicionário para lookup insensível a vírgulas/acentos/espaços extras
_CORRIDOR_ALIAS_MAP_NORM: Dict[str, List[str]] = {
    normalize_alias_key(k): v for k, v in CORRIDOR_ALIAS_MAP.items()
}
_CORRIDOR_CLASS_OVERRIDE_NORM: Dict[str, Set[str]] = {
    normalize_alias_key(k): v for k, v in CORRIDOR_CLASS_OVERRIDE.items()
}


def parse_cet_corridor_candidates(corredor: str) -> List[str]:
    """
    Gera candidatos automáticos no formato GeoSampa a partir de nomes CET
    no padrão 'NOME, AV' -> 'AV NOME'.
    """
    norm = normalize_text(corredor)
    candidates: List[str] = []
    if "," in norm:
        parts = [p.strip() for p in norm.split(",", 1)]
        if len(parts) == 2 and parts[0] and parts[1]:
            candidates.append(re.sub(r"\s+", " ", f"{parts[1]} {parts[0]}").strip())
    cleaned = norm.replace(",", "").strip()
    if cleaned and cleaned not in candidates:
        candidates.append(cleaned)
    return candidates


def extract_cgesp_via_tokens(street_names: Sequence[str], corredor: str) -> List[str]:
    """Extrai tokens centrais normalizados para casamento com strings `via` do CGE-SP."""
    tokens: Set[str] = set()
    sources = list(street_names) if street_names else [normalize_text(corredor)]
    for name in sources:
        norm = normalize_text(name).replace(",", " ").replace("(", " ").replace(")", " ")
        for tok in norm.split():
            if len(tok) >= 3 and tok not in STOPWORD_TOKENS and not tok.isdigit():
                tokens.add(tok)
    return sorted(tokens)


def sample_points_along_geometry(
    geom_31983: BaseGeometry,
    step_m: float = SAMPLE_STEP_M,
) -> List[Point]:
    """Amostra pontos ao longo de LineString / MultiLineString a cada `step_m` metros."""
    points: List[Point] = []
    lines: List[LineString] = []
    if isinstance(geom_31983, LineString):
        lines = [geom_31983]
    elif isinstance(geom_31983, MultiLineString):
        lines = list(geom_31983.geoms)
    elif hasattr(geom_31983, "geoms"):
        for g in geom_31983.geoms:
            if isinstance(g, LineString):
                lines.append(g)
            elif isinstance(g, MultiLineString):
                lines.extend(list(g.geoms))

    for line in lines:
        if line.is_empty or line.length == 0:
            continue
        length = line.length
        distances = np.arange(0.0, length, step_m)
        for d in distances:
            points.append(line.interpolate(float(d)))
        points.append(line.interpolate(float(length)))
    return points


def _compute_h3_coverage(
    geom_31983: BaseGeometry,
    transformer_to_wgs84: Transformer,
    resolution: int = DEFAULT_H3_RESOLUTION,
    step_m: float = SAMPLE_STEP_M,
) -> Tuple[List[str], List[str]]:
    """Retorna (h3_res8_cells, h3_res8_ring1_cells) ordenados e únicos."""
    pts_utm = sample_points_along_geometry(geom_31983, step_m=step_m)
    if not pts_utm:
        return [], []

    lons: List[float] = []
    lats: List[float] = []
    for p in pts_utm:
        lon, lat = transformer_to_wgs84.transform(p.x, p.y)
        lons.append(lon)
        lats.append(lat)

    pts_df = pd.DataFrame({"latitude": lats, "longitude": lons})
    pts_df = add_h3_index(pts_df, lat_col="latitude", lon_col="longitude", resolution=resolution, output_col="h3_res8")
    cells = sorted(pts_df["h3_res8"].dropna().unique().tolist())

    ring1: Set[str] = set()
    for cell in cells:
        ring1.update(get_h3_neighbors(cell, k=1))
    return cells, sorted(ring1)


def _load_inmet_stations(inmet_path: Path) -> Dict[str, Tuple[float, float]]:
    """Extrai coordenadas exatas (lat, lon) das estações INMET (A701 e A771)."""
    inmet = pd.read_parquet(
        inmet_path,
        columns=["station_code", "station_name", "station_lat", "station_lon"],
    )
    stations_df = inmet.drop_duplicates(subset=["station_code"]).sort_values("station_code")
    stations: Dict[str, Tuple[float, float]] = {}
    for _, row in stations_df.iterrows():
        code = str(row["station_code"]).strip()
        stations[code] = (float(row["station_lat"]), float(row["station_lon"]))
    logger.info(f"Estações INMET carregadas: {stations}")
    return stations


def _match_corridor_segments(
    corredor: str,
    viaria_gdf: gpd.GeoDataFrame,
    viaria_primary: gpd.GeoDataFrame,
) -> Tuple[gpd.GeoDataFrame, str, List[str]]:
    """Retorna (sub_gdf, match_source, matched_names) para um corredor CET."""
    alias_key = normalize_alias_key(corredor)
    class_filter = _CORRIDOR_CLASS_OVERRIDE_NORM.get(alias_key)

    if alias_key in _CORRIDOR_ALIAS_MAP_NORM:
        target_names = _CORRIDOR_ALIAS_MAP_NORM[alias_key]
        sub = viaria_primary[viaria_primary["nm_norm"].isin(target_names)]
        if class_filter is not None:
            sub_filtered = sub[sub["dc_tipo_classificacao_viaria"].isin(class_filter)]
            if not sub_filtered.empty:
                sub = sub_filtered
        if sub.empty:
            # Fallback para todas as classes caso túnel/viaduto esteja como Local
            sub = viaria_gdf[viaria_gdf["nm_norm"].isin(target_names)]
        if not sub.empty:
            matched_names = sorted(sub["nm_norm"].unique().tolist())
            return sub, "geosampa_alias", matched_names

    # Tentativa automática ("NAME, AV" -> "AV NAME")
    candidates = parse_cet_corridor_candidates(corredor)
    sub = viaria_primary[viaria_primary["nm_norm"].isin(candidates)]
    if sub.empty:
        sub = viaria_gdf[viaria_gdf["nm_norm"].isin(candidates)]
    if not sub.empty:
        matched_names = sorted(sub["nm_norm"].unique().tolist())
        return sub, "geosampa_auto", matched_names

    return viaria_primary.iloc[0:0], "unmatched", []


def _count_connected_components(nodes: Sequence[str], edges: Sequence[Tuple[str, str]]) -> int:
    """Conta componentes fracamente conexos via BFS simples (stdlib apenas)."""
    adj: Dict[str, Set[str]] = {n: set() for n in nodes}
    for u, v in edges:
        if u in adj and v in adj:
            adj[u].add(v)
            adj[v].add(u)
    visited: Set[str] = set()
    components = 0
    for node in nodes:
        if node in visited:
            continue
        components += 1
        stack = [node]
        visited.add(node)
        while stack:
            cur = stack.pop()
            for nxt in adj[cur]:
                if nxt not in visited:
                    visited.add(nxt)
                    stack.append(nxt)
    return components


def build_corridor_mapping_and_graph(
    summary_path: Path = DEFAULT_SUMMARY_PATH,
    viaria_path: Path = DEFAULT_VIARIA_PATH,
    bus_corridors_path: Path = DEFAULT_BUS_CORRIDORS_PATH,
    inmet_path: Path = DEFAULT_INMET_PATH,
    mapping_out: Path = DEFAULT_MAPPING_OUT,
    geom_out: Path = DEFAULT_GEOM_OUT,
    adj_out: Path = DEFAULT_ADJ_OUT,
) -> Tuple[pd.DataFrame, gpd.GeoDataFrame, pd.DataFrame]:
    """Executa o pipeline completo de mapeamento, enriquecimento e adjacência dos corredores."""
    logger.info("Carregando resumo dos corredores CET...")
    summary = pd.read_parquet(summary_path)
    selected = (
        summary.loc[summary["is_selected_top_n"]]
        .sort_values("rank_2019_2022")
        .reset_index(drop=True)
        .copy()
    )
    logger.info(f"Corredores selecionados (Top-N 2019-2022): {len(selected)}")

    logger.info(f"Carregando classificação viária GeoSampa: {viaria_path} ...")
    viaria = gpd.read_file(viaria_path)
    if viaria.crs is None:
        viaria = viaria.set_crs(CRS_WGS84)
    elif str(viaria.crs) != CRS_WGS84:
        viaria = viaria.to_crs(CRS_WGS84)

    before_drop = len(viaria)
    viaria = viaria[viaria.geometry.notnull() & ~viaria.geometry.is_empty].copy()
    logger.info(f"Feições viárias válidas: {len(viaria)}/{before_drop} (CRS={viaria.crs})")
    viaria["nm_norm"] = viaria["nm_logradouro_completo"].map(normalize_text)
    viaria_primary = viaria[viaria["dc_tipo_classificacao_viaria"].isin(PRIMARY_ROAD_CLASSES)].copy()
    logger.info(
        f"Feições em classes funcionais primárias {sorted(PRIMARY_ROAD_CLASSES)}: {len(viaria_primary)}"
    )

    logger.info(f"Carregando corredores de ônibus GeoSampa: {bus_corridors_path} ...")
    bus_raw = gpd.read_file(bus_corridors_path)
    if bus_raw.crs is None:
        bus_raw = bus_raw.set_crs(CRS_WGS84)
    bus_active = filter_active_corridors(bus_raw)
    bus_active = bus_active[bus_active.geometry.notnull() & ~bus_active.geometry.is_empty].copy()
    logger.info(
        f"Corredores de ônibus filtrados via filter_active_corridors ('Em Operação'): "
        f"{len(bus_active)}/{len(bus_raw)}"
    )
    bus_active_utm = bus_active.to_crs(CRS_UTM_SP)
    bus_active_utm["buffer_geom"] = bus_active_utm.geometry.buffer(BUS_BUFFER_M)
    bus_buffer_union = unary_union(bus_active_utm["buffer_geom"].tolist())

    # Estações INMET em UTM 23S para cálculo exato de distância em km
    inmet_stations = _load_inmet_stations(inmet_path)
    to_utm = Transformer.from_crs(CRS_WGS84, CRS_UTM_SP, always_xy=True)
    to_wgs84 = Transformer.from_crs(CRS_UTM_SP, CRS_WGS84, always_xy=True)
    inmet_pts_utm = {
        code: Point(*to_utm.transform(lon, lat))
        for code, (lat, lon) in inmet_stations.items()
    }

    records: List[Dict[str, object]] = []
    geoms_wgs84: List[Optional[BaseGeometry]] = []
    geoms_utm: Dict[str, BaseGeometry] = {}

    # Cache por nome de corredor CET para evitar refazer unary_union/H3/buffer para ambos os sentidos
    corredor_cache: Dict[str, Dict[str, object]] = {}

    for _, row in selected.iterrows():
        corridor_id = str(row["corridor_id"])
        corredor = str(row["corredor"])
        sentido = str(row["sentido"])
        regiao_moda = str(row["regiao_moda"]) if pd.notnull(row["regiao_moda"]) else ""

        if corredor not in corredor_cache:
            sub, match_source, matched_names = _match_corridor_segments(
                corredor=corredor,
                viaria_gdf=viaria,
                viaria_primary=viaria_primary,
            )
            if sub.empty:
                logger.warning(f"Corredor SEM geometria no GeoSampa: {corredor}")
                corredor_cache[corredor] = {
                    "match_source": "unmatched",
                    "n_segments": 0,
                    "matched_geosampa_names": [],
                    "geom_wgs84": None,
                    "geom_utm": None,
                    "length_m": np.nan,
                    "centroid_lat": np.nan,
                    "centroid_lon": np.nan,
                    "h3_res8_cells": [],
                    "h3_res8_ring1_cells": [],
                    "active_bus_overlap_m": 0.0,
                    "active_bus_overlap_pct": 0.0,
                    "has_active_bus_corridor": False,
                    "active_bus_corridor_names": "",
                    "dist_a701_km": np.nan,
                    "dist_a771_km": np.nan,
                    "nearest_inmet_station": "",
                    "cgesp_via_tokens": extract_cgesp_via_tokens([], corredor),
                }
            else:
                geom_wgs = unary_union(sub.geometry.tolist())
                geom_utm = gpd.GeoSeries([geom_wgs], crs=CRS_WGS84).to_crs(CRS_UTM_SP).iloc[0]
                length_m = float(geom_utm.length)
                rep_pt_utm = geom_utm.representative_point()
                rep_lon, rep_lat = to_wgs84.transform(rep_pt_utm.x, rep_pt_utm.y)

                h3_cells, h3_ring1 = _compute_h3_coverage(
                    geom_utm,
                    transformer_to_wgs84=to_wgs84,
                    resolution=DEFAULT_H3_RESOLUTION,
                    step_m=SAMPLE_STEP_M,
                )

                # Sobreposição com corredores de ônibus ativos (buffer de 50m)
                overlap_geom = geom_utm.intersection(bus_buffer_union)
                overlap_m = float(overlap_geom.length) if not overlap_geom.is_empty else 0.0
                overlap_pct = (overlap_m / length_m * 100.0) if length_m > 0 else 0.0
                has_bus = bool(
                    (overlap_pct >= BUS_MIN_OVERLAP_PCT) and (overlap_m >= BUS_MIN_OVERLAP_M)
                )

                bus_names_set: Set[str] = set()
                if has_bus:
                    for _, brow in bus_active_utm.iterrows():
                        inter = geom_utm.intersection(brow["buffer_geom"])
                        if not inter.is_empty and inter.length >= BUS_NAME_MIN_OVERLAP_M:
                            nm = str(brow.get("nm_corredor") or "").strip()
                            if nm:
                                bus_names_set.add(nm)

                # Distância até estações INMET
                dist_a701_km = float(rep_pt_utm.distance(inmet_pts_utm["A701"]) / 1000.0)
                dist_a771_km = float(rep_pt_utm.distance(inmet_pts_utm["A771"]) / 1000.0)
                nearest_station = "A701" if dist_a701_km <= dist_a771_km else "A771"

                corredor_cache[corredor] = {
                    "match_source": match_source,
                    "n_segments": int(len(sub)),
                    "matched_geosampa_names": matched_names,
                    "geom_wgs84": geom_wgs,
                    "geom_utm": geom_utm,
                    "length_m": length_m,
                    "centroid_lat": float(rep_lat),
                    "centroid_lon": float(rep_lon),
                    "h3_res8_cells": h3_cells,
                    "h3_res8_ring1_cells": h3_ring1,
                    "active_bus_overlap_m": overlap_m,
                    "active_bus_overlap_pct": overlap_pct,
                    "has_active_bus_corridor": has_bus,
                    "active_bus_corridor_names": " | ".join(sorted(bus_names_set)),
                    "dist_a701_km": dist_a701_km,
                    "dist_a771_km": dist_a771_km,
                    "nearest_inmet_station": nearest_station,
                    "cgesp_via_tokens": extract_cgesp_via_tokens(matched_names, corredor),
                }

        info = corredor_cache[corredor]
        geoms_wgs84.append(info["geom_wgs84"])
        if info["geom_utm"] is not None:
            geoms_utm[corridor_id] = info["geom_utm"]

        records.append(
            {
                "corridor_id": corridor_id,
                "corredor": corredor,
                "sentido": sentido,
                "regiao_moda": regiao_moda,
                "rank_2019_2022": int(row["rank_2019_2022"]),
                "total_extensao_2019_2022_m": float(row["total_extensao_2019_2022_m"]),
                "total_extensao_2023_m": float(row["total_extensao_2023_m"]),
                "n_nonzero_slots_2019_2022": int(row["n_nonzero_slots_2019_2022"]),
                "match_source": str(info["match_source"]),
                "n_segments": int(info["n_segments"]),
                "matched_geosampa_names": list(info["matched_geosampa_names"]),
                "length_m": float(info["length_m"]) if pd.notnull(info["length_m"]) else np.nan,
                "centroid_lat": float(info["centroid_lat"]) if pd.notnull(info["centroid_lat"]) else np.nan,
                "centroid_lon": float(info["centroid_lon"]) if pd.notnull(info["centroid_lon"]) else np.nan,
                "h3_res8_cells": list(info["h3_res8_cells"]),
                "n_h3_res8_cells": int(len(info["h3_res8_cells"])),
                "h3_res8_ring1_cells": list(info["h3_res8_ring1_cells"]),
                "n_h3_res8_ring1_cells": int(len(info["h3_res8_ring1_cells"])),
                "has_active_bus_corridor": bool(info["has_active_bus_corridor"]),
                "active_bus_overlap_m": float(info["active_bus_overlap_m"]),
                "active_bus_overlap_pct": float(info["active_bus_overlap_pct"]),
                "active_bus_corridor_names": str(info["active_bus_corridor_names"]),
                "dist_a701_km": float(info["dist_a701_km"]) if pd.notnull(info["dist_a701_km"]) else np.nan,
                "dist_a771_km": float(info["dist_a771_km"]) if pd.notnull(info["dist_a771_km"]) else np.nan,
                "nearest_inmet_station": str(info["nearest_inmet_station"]),
                "cgesp_zona": CET_REGION_TO_CGESP_ZONA.get(regiao_moda, ""),
                "cgesp_via_tokens": list(info["cgesp_via_tokens"]),
            }
        )

    mapping_df = pd.DataFrame(records)

    # Construir GeoDataFrame para GeoJSON (serializar colunas de lista como JSON string)
    list_cols = ["matched_geosampa_names", "h3_res8_cells", "h3_res8_ring1_cells", "cgesp_via_tokens"]
    geom_props = mapping_df.copy()
    for col in list_cols:
        geom_props[col] = geom_props[col].map(lambda x: json.dumps(x, ensure_ascii=False))
    corridor_gdf = gpd.GeoDataFrame(geom_props, geometry=geoms_wgs84, crs=CRS_WGS84)

    # Construir grafo direcionado de adjacência
    logger.info("Construindo grafo direcionado de adjacência entre os 60 corredores...")
    edge_rows: List[Dict[str, object]] = []
    n_nodes = len(mapping_df)

    # Pré-calcular distância geométrica entre pares distintos (cache por par de nomes `corredor`)
    corredor_geom_utm: Dict[str, BaseGeometry] = {
        k: v["geom_utm"] for k, v in corredor_cache.items() if v["geom_utm"] is not None
    }
    pair_dist_cache: Dict[Tuple[str, str], float] = {}
    unique_corredores = sorted(corredor_geom_utm.keys())
    for i, c1 in enumerate(unique_corredores):
        g1 = corredor_geom_utm[c1]
        for c2 in unique_corredores[i + 1 :]:
            d = float(g1.distance(corredor_geom_utm[c2]))
            pair_dist_cache[(c1, c2)] = d
            pair_dist_cache[(c2, c1)] = d

    rows_meta = mapping_df[["corridor_id", "corredor", "sentido"]].to_dict(orient="records")
    for i in range(n_nodes):
        src = rows_meta[i]
        src_id = src["corridor_id"]
        src_cor = src["corredor"]
        src_sen = src["sentido"]
        src_group = PARALLEL_CORRIDOR_GROUPS.get(src_cor)

        for j in range(n_nodes):
            if i == j:
                continue  # ZERO self-loops
            dst = rows_meta[j]
            dst_id = dst["corridor_id"]
            dst_cor = dst["corredor"]
            dst_sen = dst["sentido"]
            dst_group = PARALLEL_CORRIDOR_GROUPS.get(dst_cor)

            edge_type: Optional[str] = None
            dist_m: float = np.nan

            if src_cor == dst_cor and src_sen != dst_sen:
                edge_type = "same_corridor_opposite_dir"
                dist_m = 0.0
            elif (
                src_group is not None
                and src_group == dst_group
                and src_cor != dst_cor
                and src_sen == dst_sen
            ):
                edge_type = "parallel_corridor_same_dir"
                dist_m = pair_dist_cache.get((src_cor, dst_cor), 0.0)
            else:
                if src_cor in corredor_geom_utm and dst_cor in corredor_geom_utm:
                    d = pair_dist_cache.get((src_cor, dst_cor), np.inf)
                    if d <= SPATIAL_TRANSFER_MAX_DIST_M:
                        edge_type = "spatial_transfer"
                        dist_m = d

            if edge_type is not None:
                weight = float(1.0 / (1.0 + dist_m / 100.0))
                edge_rows.append(
                    {
                        "src_corridor_id": src_id,
                        "dst_corridor_id": dst_id,
                        "edge_type": edge_type,
                        "distance_m": np.float32(dist_m),
                        "is_direct_intersection": bool(dist_m <= DIRECT_INTERSECTION_MAX_DIST_M),
                        "weight": np.float32(weight),
                    }
                )

    adj_df = pd.DataFrame(edge_rows)
    if not adj_df.empty:
        denom = adj_df.groupby(["dst_corridor_id", "edge_type"])["weight"].transform("sum")
        adj_df["weight_norm"] = np.float32(adj_df["weight"] / denom)
        adj_df = adj_df.sort_values(
            ["edge_type", "dst_corridor_id", "distance_m", "src_corridor_id"]
        ).reset_index(drop=True)
    else:
        adj_df["weight_norm"] = pd.Series(dtype="float32")

    # Validações e logs resumidos
    matched_count = int((mapping_df["match_source"] != "unmatched").sum())
    logger.info(
        f"Taxa de casamento GeoSampa: {matched_count}/{len(mapping_df)} "
        f"| fontes={mapping_df['match_source'].value_counts().to_dict()}"
    )

    valid_coords = mapping_df.dropna(subset=["centroid_lat", "centroid_lon"])
    in_bbox = (
        valid_coords["centroid_lat"].between(SP_LAT_MIN, SP_LAT_MAX)
        & valid_coords["centroid_lon"].between(SP_LON_MIN, SP_LON_MAX)
    )
    logger.info(f"Centróides dentro da bbox de SP: {int(in_bbox.sum())}/{len(valid_coords)}")
    logger.info(
        f"Estação INMET mais próxima: {mapping_df['nearest_inmet_station'].value_counts().to_dict()}"
    )
    logger.info(
        f"Corredores com corredor de ônibus ativo (>={BUS_MIN_OVERLAP_M:.0f}m e >={BUS_MIN_OVERLAP_PCT:.0f}%): "
        f"{int(mapping_df['has_active_bus_corridor'].sum())}/{len(mapping_df)}"
    )

    if not adj_df.empty:
        assert (adj_df["src_corridor_id"] != adj_df["dst_corridor_id"]).all(), "Self-loop detectado!"
        logger.info(
            f"Grafo de adjacência: {len(adj_df)} arestas direcionadas "
            f"| por tipo={adj_df['edge_type'].value_counts().to_dict()}"
        )
        st_edges = adj_df[adj_df["edge_type"] == "spatial_transfer"]
        in_deg = st_edges.groupby("dst_corridor_id").size().reindex(mapping_df["corridor_id"], fill_value=0)
        isolated = in_deg[in_deg == 0].index.tolist()
        logger.info(
            f"In-degree spatial_transfer: min={in_deg.min()}, mean={in_deg.mean():.2f}, max={in_deg.max()} "
            f"| isolados={len(isolated)}"
        )
        if isolated:
            logger.warning(f"Corredores sem vizinhos spatial_transfer: {isolated}")
        n_comp = _count_connected_components(
            mapping_df["corridor_id"].tolist(),
            list(zip(adj_df["src_corridor_id"], adj_df["dst_corridor_id"])),
        )
        logger.info(f"Componentes fracamente conexos (grafo completo): {n_comp}")

    # Salvar artefatos
    mapping_out.parent.mkdir(parents=True, exist_ok=True)
    mapping_df.to_parquet(mapping_out, index=False)
    logger.info(f"Salvo: {mapping_out} ({mapping_df.shape})")

    geom_out.parent.mkdir(parents=True, exist_ok=True)
    corridor_gdf.to_file(geom_out, driver="GeoJSON")
    logger.info(f"Salvo: {geom_out} ({len(corridor_gdf)} feições, CRS={corridor_gdf.crs})")

    adj_out.parent.mkdir(parents=True, exist_ok=True)
    adj_df.to_parquet(adj_out, index=False)
    logger.info(f"Salvo: {adj_out} ({adj_df.shape})")

    return mapping_df, corridor_gdf, adj_df


if __name__ == "__main__":
    build_corridor_mapping_and_graph()
