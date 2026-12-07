#!/usr/bin/env python3
"""Batch-download LIBERO and RoboCasa open kitchen assets into ``assets/open-objects``.

Layout under ``--out``::

    libero/               # full lerobot/libero-assets snapshot (CC BY 4.0)
    robocasa/archives/    # RoboCasa ZIPs (CC BY 4.0), object archives by default
    robocasa/<archive>/   # optional unzip of those archives (--extract-robocasa)
    MANIFEST.json

Uses ``HF_ENDPOINT`` (default ``https://hf-mirror.com``) so blocked huggingface.co
paths still work. Re-running is incremental: existing complete files are kept.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import time
import zipfile
from pathlib import Path

from huggingface_hub import hf_hub_download, snapshot_download
from huggingface_hub.errors import HfHubHTTPError

LIBERO_REPO = "lerobot/libero-assets"
ROBOCASA_REPO = "jianzhang96/robocasa-assets"
ROBOCASA_FILES = (
    "sketchfab.zip",       # ~57 MiB
    "lightwheel.zip",      # ~205 MiB
    "fixtures.zip",        # ~451 MiB
    "textures.zip",        # ~513 MiB
    "generative_textures.zip",  # ~565 MiB
    "objaverse.zip",       # ~2.0 GiB
)
ROBOCASA_OBJECT_FILES = ("sketchfab.zip", "lightwheel.zip", "objaverse.zip")
DEFAULT_OUT = Path(__file__).resolve().parents[1] / "assets" / "open-objects"

# Prefer kitchen object packs first; scenes/articulated can fill later.
LIBERO_PRIORITY = (
    "stable_scanned_objects/*",
    "turbosquid_objects/*",
    "stable_hope_objects/*",
    "textures/*",
    "articulated_objects/*",
    "scenes/*",
    "*.xml",
    "*.stl",
    ".gitattributes",
)


def _env_endpoint() -> str:
    return os.environ.get("HF_ENDPOINT", "https://hf-mirror.com")


def _retry(label: str, fn, *, attempts: int = 8, base_sleep: float = 15.0):
    last = None
    for i in range(attempts):
        try:
            return fn()
        except HfHubHTTPError as exc:
            last = exc
            status = getattr(exc.response, "status_code", None)
            if status not in (429, 500, 502, 503, 504) and "429" not in str(exc):
                raise
            sleep_s = base_sleep * (2 ** i)
            print(f"[{label}] HTTP {status or 429}; retry {i + 1}/{attempts} in {sleep_s:.0f}s", flush=True)
            time.sleep(sleep_s)
        except (OSError, ConnectionError, TimeoutError) as exc:
            last = exc
            sleep_s = base_sleep * (2 ** i)
            print(f"[{label}] {type(exc).__name__}: {exc}; retry {i + 1}/{attempts} in {sleep_s:.0f}s", flush=True)
            time.sleep(sleep_s)
    raise RuntimeError(f"{label}: giving up after {attempts} attempts") from last


def download_libero(out: Path, max_workers: int = 2) -> dict:
    dest = out / "libero"
    dest.mkdir(parents=True, exist_ok=True)
    print(f"[libero] snapshot {LIBERO_REPO} -> {dest} (workers={max_workers})", flush=True)
    t0 = time.time()

    def _one_pass(patterns: tuple[str, ...] | None = None):
        kwargs = dict(
            repo_id=LIBERO_REPO,
            repo_type="dataset",
            local_dir=str(dest),
            endpoint=_env_endpoint(),
            max_workers=max_workers,
        )
        if patterns is not None:
            kwargs["allow_patterns"] = list(patterns)
        return snapshot_download(**kwargs)

    # Download priority groups sequentially so a 429 mid-run still keeps object packs.
    for group in LIBERO_PRIORITY:
        print(f"[libero] pass allow_patterns={group!r}", flush=True)
        _retry(f"libero:{group}", lambda g=group: _one_pass((g,)))
    # Final catch-all for anything missed (root files, etc.).
    path = _retry("libero:all", lambda: _one_pass(None))
    return {
        "repo": LIBERO_REPO,
        "path": str(path),
        "seconds": round(time.time() - t0, 1),
        "license": "CC-BY-4.0",
        "max_workers": max_workers,
    }


def _copy_if_present(src: Path, dst: Path) -> bool:
    if not src.is_file() or src.stat().st_size < 1024:
        return False
    if dst.is_file() and dst.stat().st_size == src.stat().st_size:
        print(f"[robocasa] keep existing {dst.name} ({dst.stat().st_size} bytes)", flush=True)
        return True
    dst.parent.mkdir(parents=True, exist_ok=True)
    print(f"[robocasa] copy {src} -> {dst}", flush=True)
    shutil.copy2(src, dst)
    return True


def download_robocasa(out: Path, names: list[str], cache_candidates: list[Path]) -> dict:
    dest = out / "robocasa" / "archives"
    dest.mkdir(parents=True, exist_ok=True)
    files = {}
    for name in names:
        target = dest / name
        # Prefer a local complete copy when available.
        for cache_root in cache_candidates:
            if _copy_if_present(cache_root / name, target):
                break
        if target.is_file() and target.stat().st_size > 1024 * 1024:
            # Already present and >1 MiB; still verify via hub if tiny leftovers.
            files[name] = {"path": str(target), "bytes": target.stat().st_size, "source": "local-or-prior"}
            # Re-download only if the hub reports a larger expected size? Keep simple: skip if large.
            if target.stat().st_size > 10 * 1024 * 1024:
                print(f"[robocasa] skip download (present) {name}", flush=True)
                continue
        print(f"[robocasa] download {ROBOCASA_REPO}/{name}", flush=True)
        t0 = time.time()

        def _dl():
            return hf_hub_download(
                repo_id=ROBOCASA_REPO,
                filename=name,
                repo_type="dataset",
                local_dir=str(dest),
                endpoint=_env_endpoint(),
            )

        path = _retry(f"robocasa:{name}", _dl, attempts=10, base_sleep=20.0)
        resolved = Path(path)
        if resolved.resolve() != target.resolve() and resolved.is_file():
            if not target.exists():
                shutil.move(str(resolved), str(target))
            resolved = target
        files[name] = {
            "path": str(resolved),
            "bytes": resolved.stat().st_size if resolved.is_file() else None,
            "seconds": round(time.time() - t0, 1),
            "source": "huggingface",
        }
        print(f"[robocasa] done {name} -> {files[name]}", flush=True)
        time.sleep(2.0)  # gentle gap between large ZIP requests
    return {
        "repo": ROBOCASA_REPO,
        "license": "CC-BY-4.0",
        "files": files,
    }


def extract_robocasa(out: Path, names: list[str]) -> dict:
    """Unzip each archive into ``robocasa/``; every archive has a top-level ``<archive>/`` folder."""
    extracted = out / "robocasa"
    done = {}
    for name in names:
        zpath = extracted / "archives" / name
        if not zpath.is_file():
            done[name] = {"ok": False, "error": "missing zip"}
            continue
        target = extracted
        marker = extracted / f".{name}.extract_ok"
        if marker.is_file():
            print(f"[robocasa] already extracted {name}", flush=True)
            done[name] = {"ok": True, "path": str(target), "skipped": True}
            continue
        print(f"[robocasa] extract {zpath} -> {target}", flush=True)
        t0 = time.time()
        target.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(zpath) as zf:
            zf.extractall(target)
        marker.write_text(f"{zpath.name}\n", encoding="utf-8")
        done[name] = {"ok": True, "path": str(target), "seconds": round(time.time() - t0, 1)}
    return done


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out",
        type=Path,
        default=DEFAULT_OUT,
        help="Destination root for LIBERO + RoboCasa assets (default: steward/assets/open-objects)",
    )
    parser.add_argument(
        "--robocasa-file", action="append", choices=ROBOCASA_FILES, dest="robocasa_files",
        help="RoboCasa ZIP to download (repeatable); default: the object archives "
             + ", ".join(ROBOCASA_OBJECT_FILES),
    )
    parser.add_argument(
        "--skip-libero", action="store_true",
        help="Do not download lerobot/libero-assets",
    )
    parser.add_argument(
        "--skip-robocasa", action="store_true",
        help="Do not download RoboCasa ZIPs",
    )
    parser.add_argument(
        "--extract-robocasa", action="store_true",
        help="Unzip RoboCasa archives into robocasa/<archive>/",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        action="append",
        default=[],
        help="Optional local directories that already contain RoboCasa ZIPs (repeatable)",
    )
    parser.add_argument(
        "--max-workers", type=int, default=2,
        help="LIBERO snapshot concurrency (keep low to avoid HF mirror 429)",
    )
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
    print(f"HF_ENDPOINT={_env_endpoint()}", flush=True)
    print(f"out={args.out}", flush=True)

    caches = list(args.cache_dir)
    robocasa_files = args.robocasa_files or list(ROBOCASA_OBJECT_FILES)

    manifest: dict = {
        "out": str(args.out),
        "hf_endpoint": _env_endpoint(),
        "started": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "libero": None,
        "robocasa": None,
        "robocasa_extract": None,
    }
    # RoboCasa first: few large ZIPs, less 429 pressure than LIBERO's hundreds of files.
    if not args.skip_robocasa:
        manifest["robocasa"] = download_robocasa(args.out, robocasa_files, caches)
        if args.extract_robocasa:
            manifest["robocasa_extract"] = extract_robocasa(args.out, robocasa_files)
    if not args.skip_libero:
        manifest["libero"] = download_libero(args.out, max_workers=args.max_workers)
    if args.extract_robocasa and args.skip_robocasa:
        manifest["robocasa_extract"] = extract_robocasa(args.out, robocasa_files)

    manifest["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    man_path = args.out / "MANIFEST.json"
    man_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    readme = args.out / "README.md"
    if not readme.exists():
        readme.write_text(
            "# Steward open kitchen assets\n\n"
            "- `libero/`: [lerobot/libero-assets](https://huggingface.co/datasets/lerobot/libero-assets) (CC BY 4.0)\n"
            "- `robocasa/`: [jianzhang96/robocasa-assets](https://huggingface.co/datasets/jianzhang96/robocasa-assets) "
            "RoboCasa simulation ZIPs (CC BY 4.0); retain upstream attribution.\n"
            "- Downloaded via `scripts/download_open_assets.py` using HF mirror when configured.\n",
            encoding="utf-8",
        )
    print(json.dumps(manifest, indent=2), flush=True)
    print(f"wrote {man_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
