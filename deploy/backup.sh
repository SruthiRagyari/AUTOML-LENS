#!/usr/bin/env bash
set -euo pipefail

# Daily database + storage backup for AutoML-Lens.
# Supports PostgreSQL (pg_dump) and SQLite (sqlite3 .backup).
APP_DIR="/opt/automl-lens"
ENV_FILE="/etc/automl-lens.env"
BACKUP_ROOT="/var/backups/automl-lens"
RETENTION_DAYS=14
STAMP="$(date -u +%Y%m%d_%H%M%S)"
DEST="${BACKUP_ROOT}/${STAMP}"

if [[ -f "${ENV_FILE}" ]]; then
  set -a
  # shellcheck disable=SC1090
  source "${ENV_FILE}"
  set +a
fi

mkdir -p "${DEST}"
chmod 700 "${BACKUP_ROOT}" "${DEST}"

DB_URL="${DATABASE_URL:-sqlite:///./automl_lens.db}"
if [[ "${DB_URL}" == postgresql* ]]; then
  echo "[backup] Dumping PostgreSQL database..."
  CLEAN_URL="${DB_URL/postgresql+psycopg:/postgresql:}"
  pg_dump "${CLEAN_URL}" | gzip > "${DEST}/database.sql.gz"
else
  RAW_PATH="${DB_URL#sqlite:///}"
  if [[ "${RAW_PATH}" != /* ]]; then
    RAW_PATH="${APP_DIR}/backend/${RAW_PATH#./}"
  fi
  echo "[backup] Backing up SQLite database ${RAW_PATH}..."
  if [[ -f "${RAW_PATH}" ]]; then
    python3 -c "
import sqlite3, sys
src = sqlite3.connect(sys.argv[1])
dst = sqlite3.connect(sys.argv[2])
with dst:
    src.backup(dst)
dst.close()
src.close()
" "${RAW_PATH}" "${DEST}/automl_lens.db"
  fi
fi

STORAGE_DIR="${STORAGE_PATH:-./storage}"
if [[ "${STORAGE_DIR}" != /* ]]; then
  STORAGE_DIR="${APP_DIR}/backend/${STORAGE_DIR#./}"
fi
if [[ -d "${STORAGE_DIR}" ]]; then
  echo "[backup] Archiving storage files from ${STORAGE_DIR}..."
  tar -czf "${DEST}/storage.tar.gz" -C "${STORAGE_DIR}" .
fi

echo "${STAMP}" > "${BACKUP_ROOT}/LATEST"
find "${BACKUP_ROOT}" -mindepth 1 -maxdepth 1 -type d -mtime +"${RETENTION_DAYS}" -exec rm -rf {} +
echo "[backup] Complete: ${DEST}"
