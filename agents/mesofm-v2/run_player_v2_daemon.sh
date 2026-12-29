#!/usr/bin/env bash
# Supervisor daemon for MESOMICRO-V2 on sniped-prod (tmux session: sniped-v2-player).
# Strict low-memory single-thread settings; reads SNIPED_API_KEY exclusively from chmod-600 .env
# inside Python (NEVER passing secrets on CLI or printing tokens).
set -euo pipefail

PLAYER_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${PLAYER_DIR}"

export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export MALLOC_ARENA_MAX=2

ENV_FILE="${PLAYER_DIR}/.env"
if [[ ! -f "${ENV_FILE}" ]]; then
  echo "[MESOMICRO-V2 DAEMON] ERROR: missing ${ENV_FILE}" >&2
  exit 1
fi
chmod 600 "${ENV_FILE}"

PY_BIN="${PLAYER_DIR}/.venv/bin/python"
if [[ ! -x "${PY_BIN}" ]]; then
  echo "[MESOMICRO-V2 DAEMON] ERROR: missing virtualenv python at ${PY_BIN}" >&2
  exit 1
fi

LOG_FILE="${PLAYER_DIR}/player_v2.log"
PID_FILE="${PLAYER_DIR}/player_v2.pid"

while true; do
  echo "[MESOMICRO-V2 DAEMON] Starting run_mesomicro_v2_player.py at $(date -u +%Y-%m-%dT%H:%M:%SZ)" >> "${LOG_FILE}"
  "${PY_BIN}" -B -u "${PLAYER_DIR}/run_mesomicro_v2_player.py" \
    --env-file "${ENV_FILE}" \
    --models-npz "${PLAYER_DIR}/shadow_v2_models_frozen.npz" \
    --manifest-json "${PLAYER_DIR}/shadow_v2_bundle_manifest.json" \
    --seed-1m-npz "${PLAYER_DIR}/meso_1m_seed_post_oct2026.npz" \
    --tail-dir "${PLAYER_DIR}/meso_1m_tail" \
    --db-path "${PLAYER_DIR}/live_trades.sqlite" \
    --heartbeat-path "${PLAYER_DIR}/heartbeat.json" \
    --heartbeat-interval-sec 15 \
    >> "${LOG_FILE}" 2>&1 &
  CHILD_PID=$!
  echo "${CHILD_PID}" > "${PID_FILE}"
  wait "${CHILD_PID}" || true
  echo "[MESOMICRO-V2 DAEMON] Process exited; restarting in 3s..." >> "${LOG_FILE}"
  sleep 3
done
