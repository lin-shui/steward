"""Adapters for independent, tool-free model calls and provisioned 910C Explorer workers."""

import json
import os
import re
import shutil
import sys
import tempfile
import uuid
from pathlib import Path

from ledger import EGO, PIN, call, write
from policy import MAX_NEW_PROBES, MODULES, ORACLES, manifest

TEXT = {"type": "string"}


def obj(**properties):
    return {
        "type": "object",
        "properties": properties,
        "required": list(properties),
        "additionalProperties": False,
    }


def choices(values):
    return {"type": "string", "enum": list(values)}


def array(items):
    return {"type": "array", "items": items}


PROPOSAL = obj(diagnosis=TEXT, edits=array(obj(file=choices(MODULES), old=TEXT, new=TEXT)))
PROBE = obj(
    task={"type": "integer", "enum": list(range(5))},
    init={"type": "integer", "enum": [0, 2, 3]},
    oracle=choices(ORACLES),
    risk=TEXT,
)
REVIEW = obj(
    block=choices(("none", "unauthorized_io", "hidden_truth", "benchmark_specific", "protected_code", "skill_cap")),
    feedback=TEXT,
    checks=dict(array(PROBE), minItems=1, maxItems=MAX_NEW_PROBES),
    unresolved=TEXT,
)
FINAL = obj(approve={"type": "boolean"}, feedback=TEXT)


def model(folder, name, prompt, schema):
    """Give each call a fresh empty directory, no tools and an explicit result schema."""
    import jsonschema

    spec = folder / (name + "-schema.json")
    write(spec, schema)
    (folder / (name + "-request.txt")).write_text(prompt, encoding="utf8")
    with tempfile.TemporaryDirectory() as tmp:
        result = Path(tmp) / "response.json"
        call(
            [
                "codex",
                "exec",
                "--ignore-user-config",
                "--skip-git-repo-check",
                "--ephemeral",
                "--disable",
                "apps",
                "--disable",
                "shell_tool",
                "--disable",
                "unified_exec",
                "-s",
                "read-only",
                "--output-schema",
                str(spec),
                "-o",
                str(result),
                "-",
            ],
            input=prompt.encode(),
            cwd=tmp,
        )
        reply = json.loads(result.read_text(encoding="utf8"))
    jsonschema.validate(reply, schema)
    write(folder / (name + ".json"), reply)
    return reply


def deploy(worker, revision, source):
    """Use the provisioned worker's immutable base. Never write through a hard link."""
    if manifest(worker / "base" / EGO) != PIN["baseline_sha256"]:
        raise ValueError("Worker base does not match the pinned experimental checkout")
    code = "snapshot-" + revision
    target = worker / code
    if not target.exists():
        with tempfile.TemporaryDirectory(dir=worker) as tmp:
            stage = Path(tmp) / "snapshot"
            shutil.copytree(worker / "base/steward", stage / "steward", copy_function=os.link)
            for name in MODULES:
                path = stage / EGO / name
                path.unlink()
                shutil.copyfile(source / name, path)
            stage.rename(target)
    if manifest(target / EGO) != manifest(source):
        raise ValueError("Worker snapshot does not match the proposed revision")
    return code


def run_episode(worker, code, task, init, lane):
    """Only the trusted driver selects the scene. Read the official result independently."""
    stage = "spatial-" + uuid.uuid4().hex
    env = {**os.environ, "STEWARD_RSI_LOCAL_WORKER": str(worker)}
    call(
        [
            sys.executable,
            str(Path(__file__).resolve().with_name("episode.py")),
            stage,
            str(task),
            str(init),
            str(lane),
            code,
        ],
        cwd=worker,
        env=env,
    )
    path = worker / stage / f"t{task}-i{init}"

    def read(name):
        return json.loads((path / name).read_text(encoding="utf8"))

    result, loaded = read("result.json"), read("loaded.json")
    if (
        result["valid"] is not True
        or result["agent_isolation"]["netns"] is not True
        or result["eval_channel"] != "pipe"
        or loaded["modules"] != read("source.json")
    ):
        raise ValueError("Invalid or non-isolated worker result")
    evaluation = result["eval"]
    actions = []
    for line in (path / "events.jsonl").read_text(encoding="utf8").splitlines():
        event = json.loads(line)
        if event.get("type") not in ("tool_call", "tool_result"):
            continue
        value = str(event.get("input", event.get("result", "")))
        value = re.sub(r"[a-zA-Z0-9+/=]{60,}", "[encoded]", value)
        value = re.sub(r"/(?:home|root|tmp|var)/[^\s'\x22]+", "[path]", value)
        actions.append([event.get("tool"), event.get("status"), value[:900]])
    if not any(a[1] == "completed" for a in actions) or "sandbox-unavailable" in str(actions):
        raise ValueError("Missing evidence of an isolated Explorer run")
    return dict(
        task=task,
        init=init,
        success=evaluation["success_ever"],
        steps=evaluation["steps"],
        actions=actions[-24:] if init != 1 else [],
        receipt=stage,
        modules=loaded["modules"],
        wrist_merge_completed=loaded["wrist_merge_completed"],
        placement_claims=loaded["placement_claims"],
    )
