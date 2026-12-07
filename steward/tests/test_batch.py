"""Exercise the dataset CLI's selection and worker process scheduling without a model."""

import argparse
import json
import sys
import threading
from types import SimpleNamespace

import pytest

from steward import batch
from steward.cli import main


def test_batch_defaults_to_train_and_test_and_prints_the_selected_workers(capsys):
    assert main(["batch", "--workers", "4", "--dry-run"]) == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["workers"] == 4
    assert {name: len(scenes) for name, scenes in plan["splits"].items()} == {"train": 23, "test": 3}


def test_batch_uses_only_the_scenes_in_the_custom_manifest(tmp_path, capsys):
    manifest = tmp_path / "selected scenes.json"
    manifest.write_text('{"version": 1, "test": ["test-occluded-search"]}', encoding="utf-8-sig")

    assert main(["batch", "--manifest", str(manifest), "--splits", "test", "--dry-run"]) == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["manifest"] == str(manifest.resolve())
    assert plan["splits"] == {"test": ["test-occluded-search"]}


@pytest.mark.parametrize(("contents", "message"), [
    ({"test": ["unknown-scene"]}, "unknown built-in scene"),
    ({"train": ["test-size-select"], "test": ["test-size-select"]}, "duplicate scene ID"),
    ({"validation": ["test-protected-glass"]}, "split 'test' contains no scenes"),
])
def test_batch_rejects_unrunnable_custom_manifests(tmp_path, contents, message):
    manifest = tmp_path / "bad-plan.json"
    manifest.write_text(json.dumps({"version": 1, **contents}), encoding="utf-8")

    with pytest.raises(SystemExit, match=message):
        main(["batch", "--manifest", str(manifest), "--splits", "test", "--dry-run"])


def test_batch_runs_two_workers_at_once_and_advances_after_a_failed_worker(tmp_path, monkeypatch):
    script = tmp_path / "worker.py"
    script.write_text(
        """import json
from pathlib import Path
import sys
import time

job = Path(sys.argv[1])
if job.name == 'queued':
    assert any((job.parent / name / 'result.json').exists() for name in ('first', 'fails'))
else:
    (job / 'ready').touch()
    deadline = time.monotonic() + 20
    while not all((job.parent / name / 'ready').exists() for name in ('first', 'fails')):
        if time.monotonic() >= deadline:
            sys.exit('the first two workers did not overlap')
        time.sleep(0.05)
if job.name == 'fails':
    sys.exit(7)
(job / 'episode.json').write_text(json.dumps({'status': 'passed', 'goal': {'complete': True}}))
""",
        encoding="utf-8",
    )
    jobs = [batch.SceneJob("test", name, tmp_path / name) for name in ("first", "fails", "queued")]
    for job in jobs:
        job.directory.mkdir()
    monkeypatch.setattr(batch, "_worker_command", lambda job, args: [sys.executable, str(script), str(job.directory)])

    results = batch._run_jobs(jobs, argparse.Namespace(workers=2, timeout_s=30), threading.Event())

    assert [result["status"] for result in results] == ["passed", "error", "passed"]
    assert results[1]["exitCode"] == 7
    assert all(json.loads((job.directory / "result.json").read_text(encoding="utf-8")) == result
               for job, result in zip(jobs, results))


def test_batch_copies_the_ego_profile_and_capabilities_into_a_fresh_home(tmp_path):
    source = tmp_path / "source"
    profile = source / "profiles" / "ego"
    modules = profile / "node_modules"
    modules.mkdir(parents=True)
    (modules / "installed.json").write_text("{}", encoding="utf-8")
    (profile / "package.json").write_text("{}", encoding="utf-8")
    (source / "sessions").mkdir()
    capabilities = source / "steward-capabilities"
    capabilities.mkdir()
    (capabilities / "initial.json").write_text("{}", encoding="utf-8")
    home = tmp_path / "worker"

    batch._copy_harness(source, home)

    assert (home / "profiles" / "ego" / "node_modules" / "installed.json").is_file()
    assert (home / "profiles" / "ego" / "package.json").is_file()
    assert not (home / "sessions").exists()
    (home / "steward-capabilities" / "initial.json").write_text('{"modified": true}', encoding="utf-8")
    assert (capabilities / "initial.json").read_text(encoding="utf-8") == "{}"


def test_a_timed_out_worker_can_stop_cleanly_and_keep_its_partial_score(tmp_path, monkeypatch):
    worker = """import json
from pathlib import Path
import sys
import time

job = Path(sys.argv[1])
deadline = time.monotonic() + 20
while not (job / 'stop').exists():
    if time.monotonic() >= deadline:
        sys.exit('no stop request')
    time.sleep(0.05)
(job / 'episode.json').write_text(json.dumps({'status': 'stopped', 'goal': {'complete': False}}))
"""
    monkeypatch.setattr(batch, "_worker_command", lambda job, args: [sys.executable, "-c", worker, str(job.directory)])
    job = batch.SceneJob("test", "slow-scene", tmp_path)

    result, = batch._run_jobs([job], argparse.Namespace(workers=1, timeout_s=0.1), threading.Event())

    assert result["status"] == "timeout"
    assert result["exitCode"] == 0
    assert result["goal"] == {"complete": False}


def test_batch_scores_the_world_after_dispatch_and_simulation_settling(tmp_path):
    sim = SimpleNamespace(time=0.0)
    tasks = []
    host = SimpleNamespace(
        scenario={"task": "Deliver the bowl", "goal": {"settleS": 0.25}}, sim=sim,
        chat=SimpleNamespace(assign=lambda agent, task: tasks.append((agent, task)),
                             turn_status=lambda _: (sim.time == 0, None, "robot-session")),
        goal_progress=lambda: {"complete": sim.time >= 0.5},
    )

    def pump(_timeout):
        sim.time += 0.25

    report = tmp_path / "episode.json"
    batch.score_episode(host, pump, report)

    assert tasks == [("robot", "Deliver the bowl")]
    assert json.loads(report.read_text(encoding="utf-8")) == {
        "status": "passed", "sessionId": "robot-session", "goal": {"complete": True}, "simTimeS": 0.5,
    }
