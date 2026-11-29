#!/usr/bin/env bash
set -euo pipefail

# Carrega variáveis opcionais do .env do coletor
if [[ -f /opt/fluxosp/.env ]]; then
    set -a
    # shellcheck disable=SC1091
    source /opt/fluxosp/.env
    set +a
fi

DATA_DIR="${SPTRANS_DATA_DIR:-/var/lib/fluxosp/sptrans}"
HEARTBEAT_PATH="${SPTRANS_HEARTBEAT_PATH:-/var/lib/fluxosp/heartbeat.json}"
RCLONE_REMOTE="${RCLONE_REMOTE:-gdrive:FluxoSP/raw/sptrans}"
RCLONE_HEARTBEAT_DIR="${RCLONE_HEARTBEAT_DIR:-gdrive:FluxoSP}"
LOCAL_RETENTION_DAYS="${LOCAL_RETENTION_DAYS:-3}"

if ! command -v rclone >/dev/null 2>&1; then
    echo "[sync] ERRO: rclone não instalado." >&2
    exit 1
fi

REMOTE_NAME="${RCLONE_REMOTE%%:*}"
if ! rclone listremotes | grep -qx "${REMOTE_NAME}:"; then
    echo "[sync] AVISO: remote '${REMOTE_NAME}:' ainda não configurado no rclone. Pulando upload."
    exit 0
fi

# Excluir o arquivo da hora UTC atual (ainda sendo escrito pelo coletor)
CURRENT_HOUR_FILE="sptrans_$(date -u +%Y%m%d_%H).jsonl.gz"

echo "[sync] Enviando arquivos fechados de ${DATA_DIR} -> ${RCLONE_REMOTE} (excluindo ${CURRENT_HOUR_FILE})..."
rclone copy "${DATA_DIR}" "${RCLONE_REMOTE}" \
    --exclude "${CURRENT_HOUR_FILE}" \
    --transfers 2 \
    --checkers 2 \
    --buffer-size 8M \
    --stats-one-line \
    --log-level INFO

if [[ -f "${HEARTBEAT_PATH}" ]]; then
    rclone copy "${HEARTBEAT_PATH}" "${RCLONE_HEARTBEAT_DIR}" --log-level ERROR || true
fi

# Limpeza segura de arquivos locais antigos (somente após upload bem-sucedido)
echo "[sync] Removendo arquivos locais com mais de ${LOCAL_RETENTION_DAYS} dias..."
find "${DATA_DIR}" -type f -name "sptrans_*.jsonl.gz" -mtime "+${LOCAL_RETENTION_DAYS}" -delete
find "${DATA_DIR}" -mindepth 1 -type d -empty -delete

echo "[sync] Sincronização concluída."
