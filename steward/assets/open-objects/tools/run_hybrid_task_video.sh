#!/usr/bin/env bash
# Ego operation video + offline NPU hybrid 3DGS compositing → *_hybrid_operation.mp4
#
# Usage (from steward/):
#   sh assets/open-objects/tools/run_hybrid_task_video.sh [ROOT] [SCENE]
#
# Env: STEWARD_PY, VELD_PY, VELD_ROOT, DOCKER (same as run_hybrid.sh)
# Skip the Ego re-run when HYBRID_DUMP already exists:
#   HYBRID_DUMP=var/steward-oo/runs/oo-libero-ego-latest/hybrid_dump \
#     sh assets/open-objects/tools/run_hybrid_task_video.sh var/steward-oo oo-libero-ego
set -euo pipefail

ROOT=${1:-var/steward-oo}
SCENE=${2:-oo-libero-ego}
HERE=$(cd "$(dirname "$0")/.." && pwd)
STEWARD_DIR=$(cd "$HERE/../.." && pwd)
STEWARD_PY=${STEWARD_PY:-"$STEWARD_DIR/.venv/bin/python"}
VELD_PY=${VELD_PY:-"${HOME}/miniconda3/envs/veld/bin/python"}
VELD_ROOT=${VELD_ROOT:-"${HOME}/veld-system-gitcode"}
SPEED=${SPEED:-8}

cd "$STEWARD_DIR"

run_steward() {
  if [[ -n "${DOCKER:-}" ]]; then
    docker exec -e MUJOCO_GL=egl -e GALLIUM_DRIVER=softpipe -e LIBGL_ALWAYS_SOFTWARE=1 \
      -e PYTHONUNBUFFERED=1 -e PYTHONPATH=src -w "$STEWARD_DIR" "$DOCKER" \
      "$@"
  else
    MUJOCO_GL=egl GALLIUM_DRIVER=softpipe LIBGL_ALWAYS_SOFTWARE=1 PYTHONUNBUFFERED=1 \
      PYTHONPATH=src "$@"
  fi
}

if [[ -z "${HYBRID_DUMP:-}" ]]; then
  echo "[1/2] Ego mission with --hybrid-dump ..."
  run_steward "$STEWARD_PY" assets/open-objects/tools/run_ego_task_video.py \
    --root "$ROOT" --scenario "$SCENE" --speed "$SPEED" --hybrid-dump
  LATEST="$ROOT/runs/${SCENE}-latest"
  HYBRID_DUMP="$LATEST/hybrid_dump"
  OUT_MP4="$LATEST/${SCENE}_hybrid_operation.mp4"
else
  LATEST=$(dirname "$HYBRID_DUMP")
  OUT_MP4="${OUT:-$LATEST/${SCENE}_hybrid_operation.mp4}"
fi

if [[ ! -d "$HYBRID_DUMP" ]]; then
  echo "missing hybrid dump: $HYBRID_DUMP" >&2
  exit 1
fi

echo "[2/2] NPU hybrid composite → $OUT_MP4"
# shellcheck disable=SC1091
if [[ -f /usr/local/Ascend/ascend-toolkit/set_env.sh ]]; then
  source /usr/local/Ascend/ascend-toolkit/set_env.sh
fi
unset PYTORCH_INSTALL_PATH PYTORCH_NPU_INSTALL_PATH
export TORCH_DEVICE_BACKEND_AUTOLOAD=0 ASCEND_RT_VISIBLE_DEVICES="${ASCEND_RT_VISIBLE_DEVICES:-0}"
export PYTHONPATH="${VELD_ROOT}/ora_infer:assets/open-objects/tools:${PYTHONPATH:-}"

"$VELD_PY" assets/open-objects/tools/npu_hybrid_video.py \
  --dump "$HYBRID_DUMP" --root "$ROOT" --out "$OUT_MP4" \
  --skip-mismatched --alpha-thr 0.08 --depth-eps 0.12

echo "mesh video:  $LATEST/${SCENE}_operation.mp4"
echo "hybrid video: $OUT_MP4"
ls -la "$OUT_MP4" 2>/dev/null || true
