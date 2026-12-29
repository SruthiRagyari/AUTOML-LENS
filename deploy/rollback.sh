#!/usr/bin/env bash
set -euo pipefail

APP_DIR="/opt/automl-lens"
WEB_ROOT="/var/www/automl-lens"
BACKUP_ROOT="/var/backups/automl-lens"
VENV_DIR="${APP_DIR}/venv"
ENV_FILE="/etc/automl-lens.env"

if [[ -f "${ENV_FILE}" ]]; then
  set -a
  # shellcheck disable=SC1090
  source "${ENV_FILE}"
  set +a
fi

if [[ ! -f "${BACKUP_ROOT}/PREV_COMMIT" ]]; then
  echo "[rollback] No PREV_COMMIT found."
  exit 1
fi
PREV_COMMIT="$(cat "${BACKUP_ROOT}/PREV_COMMIT")"
echo "[rollback] Reverting code to ${PREV_COMMIT}..."
git -C "${APP_DIR}" checkout "${PREV_COMMIT}"

if [[ -f "${BACKUP_ROOT}/LATEST" ]]; then
  STAMP="$(cat "${BACKUP_ROOT}/LATEST")"
  BDIR="${BACKUP_ROOT}/${STAMP}"
  echo "[rollback] Restoring backup ${BDIR}..."
  if [[ -f "${BDIR}/database.sql.gz" && "${DATABASE_URL:-}" == postgresql* ]]; then
    CLEAN_URL="${DATABASE_URL/postgresql+psycopg:/postgresql:}"
    gunzip -c "${BDIR}/database.sql.gz" | psql "${CLEAN_URL}"
  elif [[ -f "${BDIR}/automl_lens.db" ]]; then
    cp "${BDIR}/automl_lens.db" "${APP_DIR}/backend/automl_lens.db"
  fi
  if [[ -f "${BDIR}/storage.tar.gz" ]]; then
    mkdir -p "${APP_DIR}/backend/storage"
    tar -xzf "${BDIR}/storage.tar.gz" -C "${APP_DIR}/backend/storage"
  fi
fi

(cd "${APP_DIR}/frontend" && npm ci && npm run build)
rm -rf "${WEB_ROOT:?}"/*
cp -r "${APP_DIR}/frontend/dist/"* "${WEB_ROOT}/"

"${VENV_DIR}/bin/pip" install -q -r "${APP_DIR}/backend/requirements.txt"
systemctl restart automl-lens
systemctl reload nginx
echo "[rollback] Complete. Verify https://automl-lens.172-198-77-217.sslip.io/api/health"
