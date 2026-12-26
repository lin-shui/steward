"""Replay the fixed V0 validation set or run one LIBERO training episode for RSI."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shlex
from pathlib import Path

from .bench_driver import DriverConfig, resolve_repo_root, run_episode
from .config import BUNDLED_LIBRARY

SPLIT_SHA256 = "ee05797f17a333e95d53bdb9098a9567e33ee1fd11dd229ebb48395da41d5107"
LIBRARY_SHA256 = "912cf54d0d0d627386bb0e2e260a23c050cf52e2e23d014eafcea78a464b0ea4"
KITCHEN_SEEDS = {6: 0, 9: 1, 11: 6, 16: 10, 41: 2, 48: 4}
VALIDATION = {
    "robotwin": (0, 1, 2, 3, 6, 7),
    "libero": (1, 10, 11, 21, 22, 24),
    "robocasa": tuple(KITCHEN_SEEDS),
}


def plan(args: argparse.Namespace) -> list[DriverConfig]:
    """Resolve only the pinned split and adapter parameters. No results are read during selection."""
    from steward import benchmark

    training = args.train_index is not None
    split = "train" if training else "validation"
    root, scenes, _ = benchmark._catalog(argparse.Namespace(bench_root=args.bench_root, split=split, split_version="v2"))
    library = BUNDLED_LIBRARY.read_bytes().replace(b"\r\n", b"\n")
    if hashlib.sha256(library).hexdigest() != LIBRARY_SHA256:
        raise ValueError("The bundled library does not match V0")
    repo = resolve_repo_root(args.repo_root)
    configs = []
    for group, indices in ({"libero": (args.train_index,)} if training else VALIDATION).items():
        rows = benchmark._select(root, scenes, split, group, "v2")
        spec = scenes[group]
        for index in indices:
            if not 0 <= index < len(rows):
                raise ValueError(f"Invalid {group} {split} index {index}")
            row = rows[index]
            if row["manifestSha256"] != SPLIT_SHA256 or row["index"] != index or row["split"] != split:
                raise ValueError(f"Unexpected v2 selection for {group}/{index}")
            override = [f"seed={KITCHEN_SEEDS[index]}"] if group == "robocasa" else []
            if training:
                override = [f"init={args.init}"]
            params = benchmark._parameters(row, override)
            if not training and (params.get("key", "0") != "0" or params.get("init", "0") != "0"):
                raise ValueError(f"Changed V0 initial state for {group}/{index}")
            task = f"{params['suite']}/{params['task-id']}" if group == "libero" else params["task"]
            body = benchmark.episode_body(root, spec, row)
            command, resolved = benchmark._command(root, spec, params, body, "{port}", "{out}", "native")
            port_keys = {*spec.get("env", {}), "STEWARD_BODY", "STEWARD_BENCH_RENDERER", "STEWARD_PROFILE_PATH"}
            env = {key: value for key, value in resolved.items() if key in port_keys}
            argv = ["env", "-C", str(root), *command]
            robotwin_seed = None
            if group == "robotwin":
                seeds = root / "config" / "robotwin" / "clean-50" / task / "seed.txt"
                robotwin_seed = int(seeds.read_text(encoding="utf-8").split()[int(params["key"])])
            configs.append(DriverConfig(
                bench=group, task=task, repo_root=repo, port=args.port,
                out_dir=args.out if training else args.out / f"{group}-{index:02}",
                seed=int(params.get("seed", params.get("key", params.get("init", 0)))),
                body_override=body, port_env=env, port_cmd_template=shlex.join(argv),
                seg_config=args.seg_config or repo / "steward/config/segmentation.toml",
                dsh_template=args.dsh_template, dsh_bin=args.dsh_bin,
                baseline_params=None if training else params, robotwin_seed=robotwin_seed,
            ))
    return configs


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bench-root", type=Path, required=True, help="Installed Steward benchmark catalog and assets")
    parser.add_argument("--out", type=Path, required=True, help="Fresh validation directory or RSI episode directory")
    parser.add_argument("--repo-root", type=Path)
    parser.add_argument("--port", type=int, default=18660)
    parser.add_argument("--seg-config", type=Path)
    parser.add_argument("--dsh-template", type=Path, default=os.environ.get("DSH_HOME"))
    parser.add_argument("--dsh-bin", default="")
    parser.add_argument("--train-index", type=int, help="Use one v2 LIBERO train index inside a configured RSI run")
    parser.add_argument("--init", type=int, help="LIBERO train initial state")
    parser.add_argument("--dry-run", action="store_true", help="Validate and print the selections without running them")
    args = parser.parse_args()
    if (args.train_index is None) != (args.init is None):
        parser.error("--train-index and --init must be supplied together")
    args.out = args.out.resolve()
    configs = plan(args)
    for cfg in configs:
        print(cfg.bench, cfg.task, cfg.seed, cfg.body_override)
    if args.dry_run:
        return 0
    if args.train_index is not None:
        return run_episode(configs[0])
    if any(os.environ.get(name) for name in ("STEWARD_RSI_BRIDGE_URL", "STEWARD_RSI_MODEL_PATCH")):
        parser.error("Run the fixed validation set outside an existing RSI controller session")
    if not os.environ.get("DEEPSEEK_API_KEY", "").strip():
        parser.error("Set DEEPSEEK_API_KEY before running the validation suite")
    args.out.mkdir(parents=True, exist_ok=False)
    results = []
    for cfg in configs:
        rc = run_episode(cfg)
        if rc:
            print(f"Stopped at {cfg.out_dir.name}, inspect {cfg.out_dir / 'driver.json'}")
            return rc
        report = json.loads((cfg.out_dir / "eval.json").read_bytes())
        reason = report.get("endReason")
        if (report.get("infra_error") or type(report.get("success")) is not bool
                or reason not in {"success", "agent_done", "horizon_done", "timeout"}
                or report["success"] != (reason == "success")):
            raise ValueError(f"Invalid verdict in {cfg.out_dir}")
        results.append(dict(case=cfg.out_dir.name, task=cfg.task, params=cfg.baseline_params,
                            success=report["success"], reason=reason))
    passed = sum(row["success"] for row in results)
    summary = dict(passed=passed, total=len(results), split_sha256=SPLIT_SHA256,
                   library_sha256=LIBRARY_SHA256, world_icl=os.environ.get("STEWARD_WORLD_ICL", "shadow"),
                   episodes=results)
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"{passed}/{len(results)} ({passed / len(results):.1%})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
