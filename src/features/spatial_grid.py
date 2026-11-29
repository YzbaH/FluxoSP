from typing import List, Tuple
import pandas as pd
import h3

DEFAULT_H3_RESOLUTION = 8  # Raio aproximado de ~461 metros


_H3_V4 = hasattr(h3, "latlng_to_cell")


def _latlng_to_cell(lat: float, lon: float, resolution: int) -> str:
    if _H3_V4:
        return h3.latlng_to_cell(lat, lon, resolution)
    return h3.geo_to_h3(lat, lon, resolution)


def add_h3_index(
    df: pd.DataFrame,
    lat_col: str = "latitude",
    lon_col: str = "longitude",
    resolution: int = DEFAULT_H3_RESOLUTION,
    output_col: str = "h3_index"
) -> pd.DataFrame:
    """
    Adiciona uma coluna com o índice do hexágono Uber H3 baseado em latitude e longitude.
    """
    df = df.copy()
    df[output_col] = [
        _latlng_to_cell(lat, lon, resolution)
        if pd.notnull(lat) and pd.notnull(lon)
        else None
        for lat, lon in zip(df[lat_col], df[lon_col])
    ]
    return df


def get_h3_neighbors(h3_index: str, k: int = 1) -> List[str]:
    """
    Retorna a lista de hexágonos vizinhos (k-ring) ao hexágono de referência.
    Útil para capturar transbordamento de trânsito e efeitos espaciais em grafos.
    """
    if _H3_V4:
        return list(h3.grid_disk(h3_index, k))
    return list(h3.k_ring(h3_index, k))


def h3_to_centroid_coords(h3_index: str) -> Tuple[float, float]:
    """
    Retorna as coordenadas (latitude, longitude) do centróide de um hexágono H3.
    """
    if _H3_V4:
        return h3.cell_to_latlng(h3_index)
    return h3.h3_to_geo(h3_index)
