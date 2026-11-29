#!/usr/bin/env python3
"""
Coletor ultraleve da API SPTrans Olho Vivo v2.1 para servidores com pouca RAM (ex.: Armbian).
Usa apenas a biblioteca padrão do Python (~20-30 MB de RAM) e grava snapshots em
arquivos .jsonl.gz particionados por data/hora UTC com escrita atômica por membro gzip.
"""

import argparse
import gzip
import http.cookiejar
import json
import logging
import os
import shutil
import signal
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    stream=sys.stdout,
)
logger = logging.getLogger("fluxosp.collector")

BASE_URL = "https://api.olhovivo.sptrans.com.br/v2.1"
STOP_REQUESTED = False


def _handle_signal(signum: int, _frame: Any) -> None:
    global STOP_REQUESTED
    logger.info(f"Sinal {signum} recebido. Encerrando após o ciclo atual...")
    STOP_REQUESTED = True


class LiteSPTransClient:
    """Cliente HTTP mínimo da API Olho Vivo usando apenas urllib + CookieJar."""

    def __init__(self, token: str, timeout: int = 25):
        self.token = token
        self.timeout = timeout
        self.cookie_jar = http.cookiejar.CookieJar()
        self.opener = urllib.request.build_opener(
            urllib.request.HTTPCookieProcessor(self.cookie_jar)
        )
        self.opener.addheaders = [
            ("User-Agent", "Mozilla/5.0 (X11; Linux aarch64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"),
            ("Accept", "application/json, text/plain, */*"),
        ]
        self.is_authenticated = False

    def authenticate(self) -> bool:
        url = f"{BASE_URL}/Login/Autenticar?token={self.token}"
        req = urllib.request.Request(url, data=b"", method="POST")
        with self.opener.open(req, timeout=self.timeout) as resp:
            body = resp.read().decode("utf-8", errors="replace").strip().lower()
            self.is_authenticated = body == "true"
            if self.is_authenticated:
                logger.info("Autenticado na API Olho Vivo com sucesso.")
            else:
                logger.error(f"Falha na autenticação Olho Vivo (resposta: {body!r}).")
            return self.is_authenticated

    def get_fleet_positions(self) -> Dict[str, Any]:
        if not self.is_authenticated and not self.authenticate():
            raise RuntimeError("Não foi possível autenticar na API Olho Vivo.")

        url = f"{BASE_URL}/Posicao"
        try:
            with self.opener.open(url, timeout=self.timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except (urllib.error.URLError, json.JSONDecodeError) as err:
            logger.warning(f"Erro ao consultar /Posicao ({err}). Reautenticando e tentando novamente...")
            self.is_authenticated = False
            if not self.authenticate():
                raise RuntimeError("Falha ao reautenticar na API Olho Vivo.") from err
            with self.opener.open(url, timeout=self.timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))


def write_heartbeat(heartbeat_path: Path, data: Dict[str, Any]) -> None:
    heartbeat_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = heartbeat_path.with_suffix(".json.tmp")
    tmp_path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp_path, heartbeat_path)


def collect_once(
    client: LiteSPTransClient,
    data_dir: Path,
    heartbeat_path: Path,
) -> Optional[Path]:
    captured_at = datetime.now(timezone.utc)
    payload = client.get_fleet_positions()

    lines = payload.get("l") or []
    vehicles_count = sum(len(line.get("vs") or []) for line in lines)

    date_str = captured_at.strftime("%Y-%m-%d")
    hour_str = captured_at.strftime("%Y%m%d_%H")
    out_dir = data_dir / date_str
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / f"sptrans_{hour_str}.jsonl.gz"

    record = {
        "captured_at_utc": captured_at.isoformat(),
        "payload": payload,
    }
    raw_line = (json.dumps(record, separators=(",", ":"), ensure_ascii=False) + "\n").encode("utf-8")
    compressed_member = gzip.compress(raw_line, compresslevel=6)

    # Cada snapshot é gravado como um membro gzip completo (append seguro contra quedas de energia)
    with open(out_file, "ab") as f:
        f.write(compressed_member)
        f.flush()

    disk_free_mb = round(shutil.disk_usage(data_dir).free / (1024 * 1024), 1)
    write_heartbeat(
        heartbeat_path,
        {
            "status": "ok",
            "last_captured_at_utc": captured_at.isoformat(),
            "api_hr": payload.get("hr"),
            "lines_count": len(lines),
            "vehicles_count": vehicles_count,
            "current_file": str(out_file.relative_to(data_dir)),
            "disk_free_mb": disk_free_mb,
        },
    )
    logger.info(
        f"Snapshot gravado em {out_file.name} | hr={payload.get('hr')} | "
        f"linhas={len(lines)} | veiculos={vehicles_count} | livre={disk_free_mb} MB"
    )
    return out_file


def main() -> None:
    parser = argparse.ArgumentParser(description="Coletor leve SPTrans Olho Vivo")
    parser.add_argument("--once", action="store_true", help="Executa apenas uma coleta e encerra.")
    args = parser.parse_args()

    token = os.getenv("SPTRANS_API_TOKEN", "").strip().strip('"').strip("'")
    if not token:
        logger.error("Variável SPTRANS_API_TOKEN não definida.")
        sys.exit(1)

    data_dir = Path(os.getenv("SPTRANS_DATA_DIR", "/var/lib/fluxosp/sptrans"))
    heartbeat_path = Path(os.getenv("SPTRANS_HEARTBEAT_PATH", "/var/lib/fluxosp/heartbeat.json"))
    poll_interval = int(os.getenv("POLL_INTERVAL_SECONDS", "180"))

    signal.signal(signal.SIGTERM, _handle_signal)
    signal.signal(signal.SIGINT, _handle_signal)

    client = LiteSPTransClient(token=token)

    if args.once:
        collect_once(client, data_dir, heartbeat_path)
        return

    logger.info(
        f"Iniciando coletor contínuo SPTrans (intervalo={poll_interval}s | destino={data_dir})"
    )
    while not STOP_REQUESTED:
        cycle_start = time.monotonic()
        try:
            collect_once(client, data_dir, heartbeat_path)
        except Exception as exc:
            logger.error(f"Erro no ciclo de coleta: {exc}", exc_info=True)
            write_heartbeat(
                heartbeat_path,
                {
                    "status": "error",
                    "last_error_at_utc": datetime.now(timezone.utc).isoformat(),
                    "error": str(exc),
                },
            )

        elapsed = time.monotonic() - cycle_start
        sleep_time = max(1.0, poll_interval - elapsed)
        # Dormir em passos curtos para responder rápido a SIGTERM
        end_time = time.monotonic() + sleep_time
        while not STOP_REQUESTED and time.monotonic() < end_time:
            time.sleep(min(2.0, end_time - time.monotonic()))

    logger.info("Coletor encerrado com segurança.")


if __name__ == "__main__":
    main()
