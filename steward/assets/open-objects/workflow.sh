#!/bin/sh
# End-to-end: build kitchen → import open-objects → LIBERO furniture → compose scenarios.
# Usage (from steward/):
#   sh assets/open-objects/workflow.sh [ROOT]
# ROOT defaults to var/steward-oo. Set IMPORT_DISCOVERSE=0 / IMPORT_EMBODIEDGEN=0 for import.sh.
set -e
HERE=$(cd "$(dirname "$0")" && pwd)
STEWARD_ROOT=$(cd "$HERE/../.." && pwd)
cd "$STEWARD_ROOT"
STEWARD=${STEWARD:-.venv/bin/steward}
ROOT=${1:-var/steward-oo}
PY=${PYTHON:-.venv/bin/python}
export PYTHONPATH="${PYTHONPATH:+$PYTHONPATH:}$STEWARD_ROOT/src"

echo "[1/5] build-kitchen → $ROOT"
"$STEWARD" --root "$ROOT" build-kitchen

echo "[2/5] import.sh (LIBERO/RoboCasa/DISCOVERSE/EmbodiedGen props)"
# EmbodiedGen bulk tree is often absent locally; default skip unless explicitly enabled.
IMPORT_EMBODIEDGEN=${IMPORT_EMBODIEDGEN:-0} sh "$HERE/import.sh" "$ROOT"

# Ensure scenario demo props exist (idempotent: import-mjcf refuses duplicate names).
demo_imp() {
  src=$1 name=$2 category=$3 mass=$4; shift 4
  [ -f "$src" ] || return 0
  if "$STEWARD" --root "$ROOT" import-mjcf "$src" --name "$name" --category "$category" --mass "$mass" \
      "$@" >/dev/null 2>&1; then
    echo "imported $name"
  else
    echo "skip $name (missing source or already published)"
  fi
}
DS_ATTR="DISCOVERSE (TATP-233), MIT"
EG_ATTR="EmbodiedGenData (Horizon Robotics), Apache-2.0"
demo_imp "$HERE/discoverse/objects/ds_plate/object.xml" ds-plate plate 0.25 \
  --affordance graspable --affordance support-surface --attribution "$DS_ATTR" --license MIT
demo_imp "$HERE/discoverse/objects/ds_bowl/object.xml" ds-bowl bowl 0.20 \
  --affordance graspable --affordance container --attribution "$DS_ATTR" --license MIT
demo_imp "$HERE/discoverse/objects/ds_coffeecup/object.xml" ds-coffeecup cup 0.15 \
  --affordance graspable --affordance container --attribution "$DS_ATTR" --license MIT
demo_imp "$HERE/discoverse/objects/ds_flower_bowl/object.xml" ds-flower-bowl bowl 0.25 \
  --affordance graspable --affordance container --attribution "$DS_ATTR" --license MIT
demo_imp "$HERE/embodiedgen/objects/eg_pot/object.xml" eg-pot pot 0.90 \
  --affordance graspable --affordance container --attribution "$EG_ATTR" --license Apache-2.0

echo "[3/5] LIBERO furniture (fixed root)"
"$PY" "$HERE/tools/setup_libero_furniture.py" --root "$ROOT"

echo "[4/5] compose scenarios"
for spec in oo-libero-ego.json oo-table-stack-robot.json oo-table-stack.json; do
  "$PY" "$HERE/tools/compose_scenario.py" --root "$ROOT" "$HERE/scenarios/$spec"
done

echo "[5/5] ready. Record Ego operation video:"
echo "  PYTHONPATH=src MUJOCO_GL=egl $PY $HERE/tools/run_ego_task_video.py --root $ROOT --scenario oo-libero-ego --speed 8"
