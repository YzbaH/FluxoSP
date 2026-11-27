import os
import time
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Dict, Any, Optional
import pandas as pd
from dotenv import load_dotenv

from src.ingestion.sptrans import SPTransClient
from src.features.spatial_grid import add_h3_index

load_dotenv()
logger = logging.getLogger(__name__)


def parse_fleet_payload(payload: Dict[str, Any], captured_at: Optional[datetime] = None) -> pd.DataFrame:
    """
    Achata o payload hierárquico da API Olho Vivo (/Posicao) em um DataFrame tabular.
    Estrutura SPTrans:
      payload = {
        'hr': 'HH:MM',
        'l': [
          {
            'c': 'letreiro',
            'cl': codigo_linha,
            'sl': sentido,
            'lt0': 'origem',
            'lt1': 'destino',
            'qv': qtd_veiculos,
            'vs': [
              { 'p': prefixo, 't': timestamp, 'a': acessivel, 'py': lat, 'px': lon }
            ]
          }
        ]
      }
    """
    if captured_at is None:
        captured_at = datetime.now(timezone.utc)

    records: List[Dict[str, Any]] = []
    hr_ref = payload.get("hr", "")
    lines = payload.get("l", [])

    for line_info in lines:
        line_code = line_info.get("cl")
        line_sign = line_info.get("c")
        direction = line_info.get("sl")
        term_origin = line_info.get("lt0")
        term_dest = line_info.get("lt1")

        for v in line_info.get("vs", []):
            lat = v.get("py")
            lon = v.get("px")
            records.append({
                "captured_at": captured_at,
                "api_time_ref": hr_ref,
                "line_code": line_code,
                "line_sign": line_sign,
                "direction": direction,
                "term_origin": term_origin,
                "term_dest": term_dest,
                "vehicle_id": str(v.get("p", "")),
                "is_accessible": bool(v.get("a", False)),
                "latitude": float(lat) if lat is not None else None,
                "longitude": float(lon) if lon is not None else None,
            })

    if not records:
        return pd.DataFrame()

    df = pd.DataFrame(records)
    # Adicionar H3 na resolução padrão 8 (~460m)
    df = add_h3_index(df, lat_col="latitude", lon_col="longitude", resolution=8, output_col="h3_res8")
    return df


class FleetCollector:
    """
    Coletor periódico de telemetria da frota SPTrans com persistência em Parquet.
    """

    def __init__(
        self,
        client: Optional[SPTransClient] = None,
        output_dir: str = "data/raw/sptrans",
        poll_interval_seconds: int = 180
    ):
        self.client = client or SPTransClient()
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.poll_interval = poll_interval_seconds

    def collect_once(self) -> Optional[Path]:
        """Executa um snapshot pontual da frota e salva em Parquet."""
        captured_at = datetime.now(timezone.utc)
        logger.info("Requisitando posições da frota SPTrans...")
        
        try:
            payload = self.client.get_fleet_positions()
        except Exception as e:
            logger.error(f"Erro ao obter frota: {e}. Tentando reautenticar...")
            self.client.authenticate()
            payload = self.client.get_fleet_positions()

        df = parse_fleet_payload(payload, captured_at=captured_at)
        if df.empty:
            logger.warning("Nenhum dado retornado pela API neste instante.")
            return None

        # Particionamento por data: data/raw/sptrans/date=YYYY-MM-DD/
        date_str = captured_at.strftime("%Y-%m-%d")
        partition_dir = self.output_dir / f"date={date_str}"
        partition_dir.mkdir(parents=True, exist_ok=True)

        timestamp_str = captured_at.strftime("%Y%m%d_%H%M%S")
        file_path = partition_dir / f"fleet_{timestamp_str}.parquet"

        df.to_parquet(file_path, index=False, engine="pyarrow", compression="snappy")
        logger.info(f"Snapshot salvo com sucesso: {file_path} ({len(df)} veículos)")
        return file_path

    def run_loop(self, max_iterations: Optional[int] = None):
        """Loop de polling contínuo a cada poll_interval_seconds."""
        logger.info(f"Iniciando loop do coletor (intervalo: {self.poll_interval}s)...")
        iterations = 0
        while max_iterations is None or iterations < max_iterations:
            try:
                self.collect_once()
            except Exception as e:
                logger.error(f"Falha na coleta: {e}", exc_info=True)
            
            iterations += 1
            if max_iterations is not None and iterations >= max_iterations:
                break
            time.sleep(self.poll_interval)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    collector = FleetCollector()
    collector.collect_once()
