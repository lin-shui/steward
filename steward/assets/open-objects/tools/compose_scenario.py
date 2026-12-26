#!/usr/bin/env python3
"""Compose a scene (and optional scenario) from an open-objects JSON spec.

Specs live under ``assets/open-objects/scenarios/``. Example::

    python assets/open-objects/tools/compose_scenario.py \\
        --root var/steward-oo assets/open-objects/scenarios/oo-libero-ego.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_STEWARD_SRC = Path(__file__).resolve().parents[3] / "src"
if _STEWARD_SRC.is_dir() and str(_STEWARD_SRC) not in sys.path:
    sys.path.insert(0, str(_STEWARD_SRC))

from steward.authoring.service import AuthoringError, AuthoringService  # noqa: E402


def compose(root: Path, spec_path: Path, *, replace: bool = True) -> dict:
    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    scenario = spec.pop("scenario", None)
    name = spec["name"]
    service = AuthoringService(root.resolve())
    if replace:
        for kind in ("scenes", "scenarios"):
            path = root / kind / f"{name}.json"
            if path.exists():
                path.unlink()
    try:
        result = service.compose_scene(spec)
        if scenario is not None:
            result["scenario"] = service.save_scenario(
                {"name": name, "scene": name, **scenario}
            )
    except (AuthoringError, KeyError) as exc:
        raise SystemExit(f"compose-scenario: {exc}") from exc
    return result


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("spec", type=Path, help="JSON scene/scenario spec")
    ap.add_argument("--root", type=Path, default=Path("var/steward-oo"))
    ap.add_argument(
        "--keep",
        action="store_true",
        help="do not delete an existing scene/scenario of the same name first",
    )
    args = ap.parse_args()
    result = compose(args.root, args.spec, replace=not args.keep)
    print(json.dumps(result, indent=2, ensure_ascii=False, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
