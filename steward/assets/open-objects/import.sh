#!/bin/sh
# Import the ten kitchen objects of this directory into a Steward data root.
# Usage (from steward/): sh assets/open-objects/import.sh [ROOT]   ROOT defaults to var/steward.
# Existing asset names are refused by import-mjcf; use a fresh ROOT to re-import.
set -e
HERE=$(cd "$(dirname "$0")" && pwd)
STEWARD=${STEWARD:-.venv/bin/steward}
ROOT=${1:-var/steward}
L="$HERE/libero"
R="$HERE/robocasa/lightwheel"

imp() {  # imp SOURCE NAME CATEGORY MASS AFFORDANCE... -- ATTRIBUTION FLAGS
  src=$1 name=$2 category=$3 mass=$4; shift 4
  affordances=""
  while [ "$1" != "--" ]; do affordances="$affordances --affordance $1"; shift; done
  shift
  # shellcheck disable=SC2086 # affordance flags are word-split on purpose
  "$STEWARD" --root "$ROOT" import-mjcf "$src" --name "$name" --category "$category" --mass "$mass" \
    $affordances --attribution "$1" --license "$2" > /dev/null
  echo "imported $name"
}

LIB="LIBERO-assets (lerobot/libero-assets)"
RC="RoboCasa lightwheel objects (robocasa.ai)"
imp "$L/stable_scanned_objects/white_bowl/white_bowl.xml" libero-white-bowl bowl 0.25 graspable container -- "$LIB" CC-BY-4.0
imp "$L/stable_scanned_objects/akita_black_bowl/akita_black_bowl.xml" libero-akita-black-bowl bowl 0.28 graspable container -- "$LIB" CC-BY-4.0
imp "$L/stable_scanned_objects/plate/plate.xml" libero-plate plate 0.35 graspable support-surface -- "$LIB" CC-BY-4.0
imp "$L/turbosquid_objects/porcelain_mug/porcelain_mug.xml" libero-porcelain-mug mug 0.30 graspable container -- "$LIB" CC-BY-4.0
imp "$L/turbosquid_objects/wooden_tray/wooden_tray.xml" libero-wooden-tray tray 0.60 graspable support-surface -- "$LIB" CC-BY-4.0
imp "$R/kettle/Kettle003/model.xml" robocasa-kettle kettle 0.80 graspable container -- "$RC" CC-BY-4.0
imp "$R/pot/Pot064/model.xml" robocasa-pot pot 0.90 graspable container -- "$RC" CC-BY-4.0
imp "$R/tray/Tray002/model.xml" robocasa-tray tray 0.50 graspable support-surface -- "$RC" CC-BY-4.0
imp "$R/tupperware/Tupperware027/model.xml" robocasa-tupperware box 0.25 graspable container -- "$RC" CC-BY-4.0
imp "$R/basket/Basket026/model.xml" robocasa-basket basket 0.40 graspable container -- "$RC" CC-BY-4.0
