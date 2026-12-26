"""Keep the experimental Git references separate from the checkout and official judges."""

import difflib
import json
import subprocess
import sys
import tempfile
from pathlib import Path

from policy import MODULES, manifest

HERE = Path(__file__).resolve().parent
EGO = "steward/src/steward/ego/"
PIN = json.loads((HERE / "promotion.json").read_text(encoding="utf8"))
SHARED = "refs/heads/shared"


def write(path, data):
    tmp = path.with_suffix(".writing")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    tmp.replace(path)


def call(args, **kwargs):
    return subprocess.run(args, check=True, capture_output=True, **kwargs).stdout


def git(repo, *args):
    return call(["git", "-C", str(repo), *args]).decode().strip()


def snapshot(repo, source, parent, label):
    # Build the tree without checking out a branch or altering a user's working tree.
    entries = []
    for name in MODULES:
        blob = git(repo, "hash-object", "-w", str(source / name))
        entries.append(f"100644 blob {blob}\t{name}\n")
    tree = call(["git", "-C", str(repo), "mktree"], input="".join(entries).encode()).decode().strip()
    return git(
        repo,
        "-c",
        "user.name=Steward RSI",
        "-c",
        "user.email=rsi@localhost",
        "commit-tree",
        tree,
        *(["-p", parent] if parent else []),
        "-m",
        label,
    )


def checkout(repo, revision, folder):
    folder.mkdir(exist_ok=True)
    for name in MODULES:
        (folder / name).write_bytes(call(["git", "-C", str(repo), "show", revision + ":" + name]))


def original(folder):
    """Find the recorded pair by content, independent of commit names in the source checkout."""
    repo = HERE.parents[3]
    paths = [EGO + name for name in MODULES]
    for revision in git(repo, "rev-list", "HEAD", "--", *paths).splitlines():
        if len(git(repo, "ls-tree", revision, "--", *paths).splitlines()) != len(paths):
            continue
        for name in MODULES:
            (folder / name).write_bytes(call(["git", "-C", str(repo), "show", revision + ":" + EGO + name]))
        if manifest(folder) == PIN["baseline_sha256"]:
            return
    raise ValueError("Missing baseline blobs. Use a full checkout containing the original Universal Ego engine.")


def changes(before, after, context=0):
    return "".join(
        line
        for name in MODULES
        for line in difflib.unified_diff(
            (before / name).read_text(encoding="utf8").splitlines(True),
            (after / name).read_text(encoding="utf8").splitlines(True),
            "a/" + EGO + name,
            "b/" + EGO + name,
            n=context,
        )
    )


def check_diff(diff):
    sys.path.insert(0, str(HERE.parents[1] / "src"))
    try:
        from steward_rsi.gate import verify_diff
    finally:
        sys.path.pop(0)
    violations = verify_diff(diff)
    if violations:
        raise ValueError(f"Upstream RSI gate rejected the candidate: {violations}")


def initialize(repo):
    if not repo.exists():
        call(["git", "init", "--bare", str(repo)])
    if git(repo, "rev-parse", "--is-bare-repository") != "true":
        raise ValueError("Expected an isolated bare repository")
    if not git(repo, "for-each-ref", "--format=%(objectname)", SHARED):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp)
            original(source)
            initial = snapshot(repo, source, None, "Recorded LIBERO-Spatial baseline")
        git(repo, "update-ref", SHARED, initial, "0" * 40)
    return git(repo, "rev-parse", SHARED)


def restore(destination):
    """Extract evidence of the approved revision without executing it or updating a branch."""
    with tempfile.TemporaryDirectory() as tmp:
        source = Path(tmp)
        original(source)
        # Apply only to the two verified input blobs, outside the active checkout.
        call(
            ["git", "-c", "core.autocrlf=false", "apply", "--unidiff-zero", "--whitespace=error", "-"],
            input=(HERE / "promotion.patch").read_text(encoding="utf8").encode(),
            cwd=source,
        )
        if manifest(source) != PIN["candidate_sha256"]:
            raise ValueError("Promotion patch does not match the approved modules")
        with tempfile.TemporaryDirectory() as base:
            original(Path(base))
            check_diff(changes(Path(base), source, 3))
        for name in MODULES:
            compile((source / name).read_bytes(), name, "exec")
        destination.mkdir(parents=True, exist_ok=False)
        for name in MODULES:
            (destination / name).write_bytes((source / name).read_bytes())


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=restore.__doc__)
    parser.add_argument("destination", type=Path)
    restore(parser.parse_args().destination.resolve())
