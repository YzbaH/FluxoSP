import os
import sys
import glob
import logging
from pathlib import Path
from typing import List, Optional

# Garantir visibilidade do pacote raiz
ROOT_DIR = Path(__file__).resolve().parent.parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import duckdb
import pandas as pd
from src.features.spatial_grid import add_h3_index

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

IBGE_SP_CAPITAL = "3550308"

# Bounding box aproximado da Capital de SP para saneamento de outliers
LAT_MIN, LAT_MAX = -24.10, -23.30
LON_MIN, LON_MAX = -46.95, -46.30


def process_infosiga_sinistros(
    raw_dir: str = "data/raw",
    output_path: str = "data/processed/sinistros_sp.parquet",
    h3_resolution: int = 8
) -> Path:
    """
    Processa todos os arquivos de sinistros brutos do Infosiga em data/raw/,
    filtra a capital (IBGE 3550308), trata datas e coordenadas,
    associa aos hexágonos H3 e salva a base consolidada em Parquet.
    """
    raw_files = sorted(glob.glob(os.path.join(raw_dir, "sinistros_*.csv")))
    if not raw_files:
        raise FileNotFoundError(f"Nenhum arquivo 'sinistros_*.csv' encontrado em {raw_dir}")

    output_file = Path(output_path)
    output_file.parent.mkdir(parents=True, exist_ok=True)

    logger.info(f"Arquivos Infosiga encontrados ({len(raw_files)}): {raw_files}")
    
    con = duckdb.connect()

    # Query unificada via DuckDB para alta performance de leitura e limpeza
    files_sql = ", ".join([f"'{f}'" for f in raw_files])
    
    query = f"""
    WITH raw_union AS (
        SELECT *
        FROM read_csv(
            [{files_sql}],
            delim=';',
            header=True,
            ignore_errors=True,
            encoding='latin1',
            all_varchar=True
        )
    ),
    filtered AS (
        SELECT
            id_sinistro,
            tipo_registro,
            data_sinistro,
            COALESCE(hora_sinistro, '00:00') as hora_sinistro,
            ano_sinistro,
            mes_sinistro,
            dia_da_semana,
            turno,
            logradouro,
            numero_logradouro,
            tipo_via,
            tp_sinistro_primario,
            TRY_CAST(REPLACE(latitude, ',', '.') AS DOUBLE) as latitude,
            TRY_CAST(REPLACE(longitude, ',', '.') AS DOUBLE) as longitude,
            COALESCE(TRY_CAST(qtd_pedestre AS INTEGER), 0) as qtd_pedestre,
            COALESCE(TRY_CAST(qtd_bicicleta AS INTEGER), 0) as qtd_bicicleta,
            COALESCE(TRY_CAST(qtd_motocicleta AS INTEGER), 0) as qtd_motocicleta,
            COALESCE(TRY_CAST(qtd_automovel AS INTEGER), 0) as qtd_automovel,
            COALESCE(TRY_CAST(qtd_onibus AS INTEGER), 0) as qtd_onibus,
            COALESCE(TRY_CAST(qtd_caminhao AS INTEGER), 0) as qtd_caminhao,
            COALESCE(TRY_CAST(qtd_gravidade_fatal AS INTEGER), 0) as qtd_gravidade_fatal,
            COALESCE(TRY_CAST(qtd_gravidade_grave AS INTEGER), 0) as qtd_gravidade_grave,
            COALESCE(TRY_CAST(qtd_gravidade_leve AS INTEGER), 0) as qtd_gravidade_leve,
            COALESCE(TRY_CAST(qtd_gravidade_ileso AS INTEGER), 0) as qtd_gravidade_ileso
        FROM raw_union
        WHERE cod_ibge = '{IBGE_SP_CAPITAL}'
    )
    SELECT *
    FROM filtered
    WHERE latitude IS NOT NULL 
      AND longitude IS NOT NULL
      AND latitude BETWEEN {LAT_MIN} AND {LAT_MAX}
      AND longitude BETWEEN {LON_MIN} AND {LON_MAX}
    """
    
    logger.info("Executando extração e filtragem via DuckDB...")
    df = con.execute(query).df()
    logger.info(f"Total de sinistros válidos na Capital (com GPS sanado): {len(df):,}")

    # Tratamento de datas e horas
    logger.info("Normalizando timestamps...")
    # Formato padrão Infosiga é DD/MM/YYYY
    df["data_sinistro_clean"] = pd.to_datetime(df["data_sinistro"], format="%d/%m/%Y", errors="coerce")
    
    # Criar coluna de timestamp aproximado
    def parse_hour(h_str):
        if pd.isna(h_str) or not str(h_str).strip() or ":" not in str(h_str):
            return "00:00:00"
        parts = str(h_str).strip().split(":")
        h = parts[0].zfill(2)
        m = parts[1].zfill(2) if len(parts) > 1 else "00"
        return f"{h}:{m}:00"

    df["hora_clean"] = df["hora_sinistro"].apply(parse_hour)
    df["timestamp_sinistro"] = pd.to_datetime(
        df["data_sinistro_clean"].dt.strftime("%Y-%m-%d") + " " + df["hora_clean"],
        errors="coerce"
    )

    # Indexação H3
    logger.info(f"Indexando spatial grid Uber H3 (res={h3_resolution})...")
    df = add_h3_index(df, lat_col="latitude", lon_col="longitude", resolution=h3_resolution, output_col=f"h3_res{h3_resolution}")
    df = add_h3_index(df, lat_col="latitude", lon_col="longitude", resolution=9, output_col="h3_res9")

    # Limpeza de colunas temporárias
    df = df.drop(columns=["data_sinistro_clean", "hora_clean"])

    # Salvar em Parquet
    logger.info(f"Salvando base processada em {output_file}...")
    df.to_parquet(output_file, index=False, engine="pyarrow", compression="snappy")
    logger.info("Processamento concluído com sucesso!")
    
    return output_file


if __name__ == "__main__":
    process_infosiga_sinistros()
