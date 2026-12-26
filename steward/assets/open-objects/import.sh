#!/bin/sh
# Import curated open-objects into a Steward data root.
# Usage (from steward/): sh assets/open-objects/import.sh [ROOT]   ROOT defaults to var/steward.
# Existing asset names are refused by import-mjcf; use a fresh ROOT to re-import.
# Set IMPORT_DISCOVERSE=0 / IMPORT_EMBODIEDGEN=0 to skip those blocks (LIBERO + RoboCasa only).
set -e
HERE=$(cd "$(dirname "$0")" && pwd)
STEWARD=${STEWARD:-.venv/bin/steward}
ROOT=${1:-var/steward}
L="$HERE/libero"
R="$HERE/robocasa/lightwheel"
D="$HERE/discoverse/objects"
E="$HERE/embodiedgen/objects"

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
DS="DISCOVERSE (TATP-233 / discoverse-dev), MIT"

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

# DISCOVERSE: every free-body object.xml under discoverse/objects/ that is marked importable
# in discoverse/catalog.json. Articulated cabinets, banana (tips over), and ds_gs_* orphans
# stay in the tree for NPU/GS use but are not imported here.
if [ "${IMPORT_DISCOVERSE:-1}" != "0" ]; then
  imp "$D/ds_cup/object.xml" ds-cup cup 0.12 graspable container -- "$DS" MIT
  imp "$D/ds_coffeecup/object.xml" ds-coffeecup cup 0.15 graspable container -- "$DS" MIT
  imp "$D/ds_cup_lid/object.xml" ds-cup-lid lid 0.03 graspable -- "$DS" MIT
  imp "$D/ds_plate/object.xml" ds-plate plate 0.25 graspable support-surface -- "$DS" MIT
  imp "$D/ds_rectangle_plate/object.xml" ds-rectangle-plate plate 0.30 graspable support-surface -- "$DS" MIT
  imp "$D/ds_square_plate/object.xml" ds-square-plate plate 0.25 graspable support-surface -- "$DS" MIT
  imp "$D/ds_bowl/object.xml" ds-bowl bowl 0.20 graspable container -- "$DS" MIT
  imp "$D/ds_flower_bowl/object.xml" ds-flower-bowl bowl 0.25 graspable container -- "$DS" MIT
  imp "$D/ds_bowl_pink/object.xml" ds-bowl-pink bowl 0.20 graspable container -- "$DS" MIT
  imp "$D/ds_bowl_yellow/object.xml" ds-bowl-yellow bowl 0.20 graspable container -- "$DS" MIT
  imp "$D/ds_kiwi/object.xml" ds-kiwi kiwi 0.08 graspable -- "$DS" MIT
  imp "$D/ds_jujube/object.xml" ds-jujube jujube 0.02 graspable -- "$DS" MIT
  imp "$D/ds_lemon/object.xml" ds-lemon fruit 0.08 graspable -- "$DS" MIT
  imp "$D/ds_strawberry/object.xml" ds-strawberry fruit 0.02 graspable -- "$DS" MIT
  imp "$D/ds_steak/object.xml" ds-steak food 0.25 graspable -- "$DS" MIT
  imp "$D/ds_box/object.xml" ds-box box 0.40 graspable container -- "$DS" MIT
  imp "$D/ds_wood/object.xml" ds-wood board 0.15 graspable support-surface -- "$DS" MIT
  imp "$D/ds_spoon/object.xml" ds-spoon spoon 0.04 graspable -- "$DS" MIT
  imp "$D/ds_basket/object.xml" ds-basket basket 0.30 graspable container -- "$DS" MIT
  imp "$D/ds_coke/object.xml" ds-coke can 0.35 graspable -- "$DS" MIT
  imp "$D/ds_teapot/object.xml" ds-teapot teapot 0.40 graspable container -- "$DS" MIT
  imp "$D/ds_skillet/object.xml" ds-skillet pan 0.50 graspable -- "$DS" MIT
  imp "$D/ds_pan/object.xml" ds-pan pan 0.40 graspable -- "$DS" MIT
  imp "$D/ds_mouse/object.xml" ds-mouse mouse 0.10 graspable -- "$DS" MIT
  imp "$D/ds_mouse_pad/object.xml" ds-mouse-pad pad 0.05 graspable support-surface -- "$DS" MIT
  imp "$D/ds_left_shoe/object.xml" ds-left-shoe shoe 0.35 graspable -- "$DS" MIT
  imp "$D/ds_right_shoe/object.xml" ds-right-shoe shoe 0.35 graspable -- "$DS" MIT
  imp "$D/ds_rubbish/object.xml" ds-rubbish trash 0.05 graspable -- "$DS" MIT
  imp "$D/ds_towel/object.xml" ds-towel towel 0.10 graspable -- "$DS" MIT
  imp "$D/ds_trashbin/object.xml" ds-trashbin bin 1.50 graspable container -- "$DS" MIT
  imp "$D/ds_bridge/object.xml" ds-bridge bridge 0.05 graspable -- "$DS" MIT
  imp "$D/ds_table_cloth/object.xml" ds-table-cloth cloth 0.20 graspable support-surface -- "$DS" MIT
fi

# EmbodiedGen: every normalised MJCF+GS object under embodiedgen/objects/ (see
# embodiedgen/catalog.json). Bulk object files are local (~11 GB) and gitignored;
# rebuild with the open-objects build_library.py --embodiedgen-only pipeline if missing.
EG="EmbodiedGenData (Horizon Robotics), Apache-2.0"
if [ "${IMPORT_EMBODIEDGEN:-1}" != "0" ]; then
  if [ ! -d "$E" ] || [ -z "$(ls -A "$E" 2>/dev/null)" ]; then
    echo "skip EmbodiedGen: $E is empty (restore via build_library.py --embodiedgen-only)" >&2
  else
    # Prefer catalog for mass/category; fall back to directory listing.
    list_eg() {
      if [ -f "$HERE/embodiedgen/catalog.json" ]; then
        python3 - "$HERE/embodiedgen/catalog.json" <<'PY'
import json, sys
from pathlib import Path
for o in json.loads(Path(sys.argv[1]).read_text())["objects"]:
    if o.get("source") != "embodiedgen" or o.get("stewardImport") is False:
        continue
    aff = " ".join(o.get("affordances") or ["graspable"])
    print("\t".join([o["id"], o.get("category") or "object",
                      str(float(o.get("massKg") or 0.5)), aff]))
PY
      else
        for xml in "$E"/eg_*/object.xml; do
          [ -f "$xml" ] || continue
          oid=$(basename "$(dirname "$xml")")
          printf '%s\tobject\t0.5\tgraspable\n' "$oid"
        done
      fi
    }
    list_eg | while IFS="$(printf '\t')" read -r oid category mass aff; do
      xml="$E/$oid/object.xml"
      [ -f "$xml" ] || continue
      name=$(echo "$oid" | tr '_' '-')
      # shellcheck disable=SC2086
      imp "$xml" "$name" "$category" "$mass" $aff -- "$EG" Apache-2.0
    done
  fi
fi
