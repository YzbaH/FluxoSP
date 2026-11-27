import os
import logging
from typing import Optional
import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

IBGE_SP_CAPITAL = 3550308


def load_infosiga_events(
    file_path: str,
    filter_capital: bool = True,
    encoding: str = "latin1",
    sep: str = ";"
) -> pd.DataFrame:
    """
    Carrega e higieniza a base de eventos de sinistros do Infosiga-SP.
    
    Args:
        file_path: Caminho para o arquivo CSV de eventos (extraído do portal Infosiga).
        filter_capital: Se True, filtra apenas ocorrências na capital de SP (IBGE 3550308).
        encoding: Padrão dos arquivos do Detran-SP é 'latin1' ou 'utf-8'.
        sep: Separador de colunas (geralmente ';' nos dados do governo paulista).
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Arquivo não encontrado: {file_path}")

    logger.info(f"Lendo base Infosiga: {file_path}")
    df = pd.read_csv(file_path, sep=sep, encoding=encoding, low_memory=False)
    
    # Padronizar nomes de colunas para minúsculo
    df.columns = [col.strip().lower() for col in df.columns]

    # Filtrar capital
    if filter_capital:
        # Colunas comumente nomeadas como 'codigo_ibge', 'cod_ibge' ou 'municipio'
        if "codigo_ibge" in df.columns:
            df = df[df["codigo_ibge"] == IBGE_SP_CAPITAL].copy()
        elif "municipio" in df.columns:
            df = df[df["municipio"].str.upper() == "SAO PAULO"].copy()

    # Tratamento de coordenadas
    for coord in ["latitude", "longitude"]:
        if coord in df.columns:
            # Substituir vírgulas por pontos se vierem formatadas como string
            if df[coord].dtype == object:
                df[coord] = df[coord].astype(str).str.replace(",", ".").astype(float)

    # Remover linhas sem localização geográfica
    if "latitude" in df.columns and "longitude" in df.columns:
        linhas_antes = len(df)
        df = df.dropna(subset=["latitude", "longitude"])
        logger.info(f"Sinistros com coordenadas válidas em SP: {len(df)} (removidos {linhas_antes - len(df)} sem GPS)")

    return df
