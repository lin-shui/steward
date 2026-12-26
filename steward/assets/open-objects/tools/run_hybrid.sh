#!/usr/bin/env bash
# Mesh (GS props hidden) + NPU 3DGS props + depth-calibrated hybrid for a Steward task scene.
#
# Usage (from steward/):
#   sh assets/open-objects/tools/run_hybrid.sh [ROOT] [SCENE]
#
# Env:
#   STEWARD_PY   Python with steward + MuJoCo (default: .venv/bin/python)
#   VELD_PY      Python with torch_npu + gauss_splat (default: $HOME/miniconda3/envs/veld/bin/python)
#   VELD_ROOT    veld-system checkout containing ora_infer/
#   DOCKER       optional container name; when set, mesh dump runs via docker exec
set -euo pipefail

ROOT=${1:-var/steward-oo}
SCENE=${2:-oo-libero-ego}
HERE=$(cd "$(dirname "$0")/.." && pwd)
STEWARD_DIR=$(cd "$HERE/../.." && pwd)
STEWARD_PY=${STEWARD_PY:-"$STEWARD_DIR/.venv/bin/python"}
VELD_PY=${VELD_PY:-"${HOME}/miniconda3/envs/veld/bin/python"}
VELD_ROOT=${VELD_ROOT:-"${HOME}/veld-system-gitcode"}
OUT="$ROOT/runs/hybrid-${SCENE}"

cd "$STEWARD_DIR"
mkdir -p "$OUT"

run_steward_tool() {
  local tool=$1
  shift
  if [[ -n "${DOCKER:-}" ]]; then
    docker exec -e MUJOCO_GL=egl -e GALLIUM_DRIVER=softpipe -e LIBGL_ALWAYS_SOFTWARE=1 \
      -e PYTHONUNBUFFERED=1 -e PYTHONPATH=src -w "$STEWARD_DIR" "$DOCKER" \
      "$STEWARD_PY" "assets/open-objects/tools/${tool}" "$@"
  else
    MUJOCO_GL=egl GALLIUM_DRIVER=softpipe LIBGL_ALWAYS_SOFTWARE=1 PYTHONUNBUFFERED=1 \
      PYTHONPATH=src "$STEWARD_PY" "assets/open-objects/tools/${tool}" "$@"
  fi
}

run_steward_tool dump_camera_pose.py --root "$ROOT" --scene "$SCENE" --out "$OUT/pose.json"
run_steward_tool dump_mesh_layer.py --root "$ROOT" --scene "$SCENE" \
  --pose "$OUT/pose.json" --out "$OUT" --hide-gs-props

# shellcheck disable=SC1091
if [[ -f /usr/local/Ascend/ascend-toolkit/set_env.sh ]]; then
  source /usr/local/Ascend/ascend-toolkit/set_env.sh
fi
unset PYTORCH_INSTALL_PATH PYTORCH_NPU_INSTALL_PATH
export TORCH_DEVICE_BACKEND_AUTOLOAD=0 ASCEND_RT_VISIBLE_DEVICES="${ASCEND_RT_VISIBLE_DEVICES:-0}"
export PYTHONPATH="${VELD_ROOT}/ora_infer:assets/open-objects/tools:${PYTHONPATH:-}"

"$VELD_PY" assets/open-objects/tools/npu_hybrid_render.py \
  --root "$ROOT" --scene "$SCENE" \
  --pose "$OUT/pose.json" --mesh-dir "$OUT" \
  --out "$OUT/hybrid.png" --skip-mismatched \
  --alpha-thr 0.08 --depth-eps 0.12

echo "hybrid outputs under $OUT/"
ls -la "$OUT"/hybrid.png "$OUT"/hybrid_compare.png "$OUT"/gs_layer.png 2>/dev/null || true
