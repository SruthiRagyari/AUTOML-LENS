#!/usr/bin/env bash
set -euo pipefail

APP_DIR="/opt/automl-lens"
WEB_ROOT="/var/www/automl-lens"
VENV_DIR="${APP_DIR}/venv"
BACKUP_SCRIPT="${APP_DIR}/deploy/backup.sh"
ENV_FILE="/etc/automl-lens.env"

if [[ -f "${ENV_FILE}" ]]; then
  set -a
  # shellcheck disable=SC1090
  source "${ENV_FILE}"
  set +a
fi

PREV_COMMIT="$(git -C "${APP_DIR}" rev-parse HEAD)"
echo "${PREV_COMMIT}" > /var/backups/automl-lens/PREV_COMMIT
echo "[deploy] Previous commit: ${PREV_COMMIT}"

echo "[deploy] Step 1: Running backup before changes..."
bash "${BACKUP_SCRIPT}"

echo "[deploy] Step 2: Pulling latest main..."
git -C "${APP_DIR}" fetch origin main
git -C "${APP_DIR}" checkout main
git -C "${APP_DIR}" pull --ff-only origin main

echo "[deploy] Step 3: Installing backend dependencies..."
"${VENV_DIR}/bin/pip" install -q -r "${APP_DIR}/backend/requirements.txt"

echo "[deploy] Step 4: Running Alembic database migrations..."
(cd "${APP_DIR}/backend" && "${VENV_DIR}/bin/python" -m alembic upgrade head)

echo "[deploy] Step 5: Building frontend..."
(cd "${APP_DIR}/frontend" && npm ci && npm run build)
mkdir -p "${WEB_ROOT}"
rm -rf "${WEB_ROOT:?}"/*
cp -r "${APP_DIR}/frontend/dist/"* "${WEB_ROOT}/"

echo "[deploy] Step 6: Validating nginx and restarting services..."
nginx -t
systemctl reload nginx
systemctl restart automl-lens

echo "[deploy] Step 7: Health check..."
for i in $(seq 1 15); do
  if curl -sf http://127.0.0.1:8000/api/health > /dev/null; then
    echo "[deploy] SUCCESS - backend is healthy."
    exit 0
  fi
  sleep 2
done

echo "[deploy] ERROR - health check failed! Run: sudo bash ${APP_DIR}/deploy/rollback.sh"
exit 1
