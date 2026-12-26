"""Exercise a real private Git ledger with deterministic model and worker responses."""

import csv
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import jsonschema

import actors
import campaign
import ledger
from policy import MODULES, check_probe, distinct_probes, gained, manifest


def base(folder):
    for name in MODULES:
        (folder / name).write_text("value = 0\n", encoding="utf8")


def probe(task=0, init=0, oracle="official_success"):
    return dict(task=task, init=init, oracle=oracle, risk="check the chosen vessel")


class Campaign(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.worker = Path(tmp.name)
        self.root = self.worker / "workspace"
        self.repo = self.root / "exploration.git"
        self.calls, self.episodes = [], []
        self.probes = [probe(), probe(2, 2, "preserve_success")]
        self.block, self.vote = "none", True
        self.fail = set()
        self.occurrences = {}
        for module, key, value in (
            (ledger, "original", base),
            (campaign, "original", base),
            (campaign, "deploy", lambda worker, rev, source: source),
            (campaign, "run_episode", self.episode),
            (campaign, "model", self.model),
        ):
            override = patch.object(module, key, value)
            override.start()
            self.addCleanup(override.stop)

    def model(self, folder, name, prompt, schema):
        self.calls.append(name)
        if name == "evolver":
            self.assertNotIn("HELD_PRIVATE", prompt)
            i = int(json.loads(prompt.split("\n", 1)[1])["files"][MODULES[0]].split("=")[1]) + 1
            edit = dict(file=MODULES[0], old=f"value = {i-1}", new=f"value = {i}")
            return dict(diagnosis="test", edits=[edit])
        if name == "verifier":
            return dict(block=self.block, checks=self.probes, feedback="", unresolved="uncertain")
        self.assertIn("inconclusive", prompt)
        self.assertNotIn("HELD_PRIVATE", prompt)
        return dict(approve=self.vote, feedback="HELD_PRIVATE")

    def episode(self, worker, source, task, init, lane):
        control = source.name == "reference"
        key = (control, task, init)
        self.episodes.append(key)
        count = self.occurrences.get(key, 0) + 1
        self.occurrences[key] = count
        success = task in (1, 3) if control else (task, init, count) not in self.fail
        return dict(
            task=task,
            init=init,
            success=success,
            steps=50,
            modules=manifest(source),
            actions=["HELD_PRIVATE" if init == 1 else "pick"],
            wrist_merge_completed=1,
            placement_claims=0,
            receipt="record",
        )

    def play(self, **kwargs):
        path = campaign.run(self.worker, self.root, "fixture", **kwargs)
        self.assertFalse((self.worker / ".spatial-campaign.lock").exists())
        self.decision = path
        row = campaign.read(path)
        shared = ledger.git(self.repo, "rev-parse", ledger.SHARED)
        self.assertEqual(shared, row["revision"] if row["status"] == "promoted" else row["shared"])
        return row

    def test_unresolved_probes_reach_review_and_approval_stops_rounds(self):
        row = self.play(rounds=3)
        self.assertEqual(row["status"], "promoted")
        self.assertEqual(self.calls, ["evolver", "verifier", "verifier-final"])
        self.assertEqual([x["outcome"] for x in row["checks"]], ["passed", "inconclusive"])
        self.assertEqual({x["task"] for x in row["repeat"]}, {0, 2, 4})
        self.assertTrue(all(n == 1 for (ctrl, _, _), n in self.occurrences.items() if ctrl))

    def test_blocked_review_never_runs_candidate(self):
        self.block = "protected_code"
        self.assertEqual(self.play()["status"], "policy_blocked")
        self.assertTrue(all(x[0] for x in self.episodes))

    def test_reject_out_of_split_and_excess_probes(self):
        for probes in ([], [probe()] * 4, [probe(0, 1)]):
            self.probes = probes
            with self.assertRaises(jsonschema.ValidationError):
                self.play()
        self.assertTrue(all(x[0] for x in self.episodes))

    def test_public_failure_blocks_repeat(self):
        self.probes.append(probe(0, 3))
        self.fail.add((0, 3, 1))
        self.assertEqual(self.play()["status"], "retained")
        self.assertNotIn("verifier-final", self.calls)
        self.assertFalse(any(k[2] == 1 for k in self.episodes))

    def test_training_loss_blocks_holdout(self):
        self.fail.add((1, 0, 1))
        self.assertEqual(self.play()["status"], "retained")
        self.assertEqual(self.calls, ["evolver", "verifier"])

    def test_failed_gain_repeat_skips_holdout(self):
        self.fail.add((0, 0, 2))
        self.assertEqual(self.play()["status"], "gain_unconfirmed")
        self.assertFalse(any(k[2] == 1 for k in self.episodes))

    def test_four_of_five_never_reaches_final(self):
        self.fail.add((0, 1, 1))
        self.assertEqual(self.play()["status"], "holdout_incomplete")
        self.assertNotIn("verifier-final", self.calls)

    def test_holdout_regression(self):
        self.fail.add((1, 1, 1))
        self.assertEqual(self.play()["status"], "holdout_regression")
        self.assertNotIn("verifier-final", self.calls)

    def test_denial_and_resume_preserve_checks_and_controls(self):
        self.vote = False
        retained = self.play()
        self.assertEqual(retained["status"], "retained")
        self.vote = True
        self.probes = [probe(0, 3)]
        promoted = self.play(previous=self.decision)
        self.assertEqual(promoted["parent"], retained["revision"])
        self.assertEqual(len(promoted["checks"]), 3)
        self.assertEqual(promoted["status"], "promoted")
        self.assertTrue(all(n == 1 for (ctrl, _, _), n in self.occurrences.items() if ctrl))

    def test_multiple_rounds_do_not_feed_held_evidence_to_editor(self):
        self.vote = False
        second = self.play(rounds=2)
        self.assertEqual(second["status"], "retained")
        self.assertEqual(self.calls, ["evolver", "verifier", "verifier-final"] * 2)
        self.assertTrue(all(n == 1 for (ctrl, _, _), n in self.occurrences.items() if ctrl))

    def test_mutated_candidate_cannot_advance_shared(self):
        def mutate(folder, name, prompt, schema):
            reply = self.model(folder, name, prompt, schema)
            if name == "verifier-final":
                (folder / "source" / MODULES[0]).write_text("changed = True")
            return reply

        with patch.object(campaign, "model", mutate), self.assertRaisesRegex(ValueError, "changed after"):
            self.play()
        shared = ledger.git(self.repo, "rev-parse", ledger.SHARED)
        self.assertEqual(ledger.git(self.repo, "show", shared + ":" + MODULES[0]), "value = 0")

    def test_supplied_proposal_must_match_parent(self):
        path = self.worker / "wrong.json"
        ledger.write(path, {"parent": "wrong"})
        with self.assertRaisesRegex(ValueError, "another parent"):
            self.play(proposal=path)
        self.assertFalse(self.calls)

    def test_changed_control_cannot_be_reused(self):
        self.vote = False
        self.play()
        next((self.root / "controls").rglob("t0-i0.json")).write_text("{}")
        with self.assertRaisesRegex(ValueError, "control changed"):
            self.play()

    def test_model_cannot_approve_with_string(self):
        self.vote = "true"
        with self.assertRaises(jsonschema.ValidationError):
            self.play()
        self.assertFalse((self.worker / ".spatial-campaign.lock").exists())

    def test_reject_protected_edit_and_block_truth_access(self):
        for filename, new, error in [
            ("../world.py", "value = 1", jsonschema.ValidationError),
            (MODULES[0], 'value = "world_state.json"', ValueError),
        ]:
            original = self.model

            def bad_edit(*args):
                obj = original(*args)
                if "edits" in obj:
                    obj["edits"][0].update(file=filename, old="value = 0", new=new)
                return obj

            with patch.object(campaign, "model", bad_edit), self.assertRaises(error):
                self.play()
        self.assertTrue(all(x[0] for x in self.episodes))


class Evidence(unittest.TestCase):
    def test_910c_adapter_selects_requested_scene_and_reads_official_channel(self):
        with tempfile.TemporaryDirectory() as tmp:
            worker = Path(tmp) / "worker"
            base_dir = worker / "base" / ledger.EGO
            base_dir.mkdir(parents=True)
            ledger.original(base_dir)
            code = actors.deploy(worker, "test", base_dir)
            driver = worker / "driver"
            driver.mkdir()
            (driver / "episode_driver_netns_v2.py").write_text(
                """import json, os, pathlib, sys
args = sys.argv
assert args[args.index('--scenario')+1] == 'libero:libero_spatial:4:0'
assert '--agent-netns' in args and os.environ['NPU_DEVICE'] == '6'
out = pathlib.Path(args[args.index('--out')+1])
files = {
    'loaded.json':dict(modules=json.loads((out/'source.json').read_text()),wrist_merge_completed=1,placement_claims=1),
    'result.json':dict(valid=True,eval_channel='pipe',agent_isolation=dict(netns=True),eval=dict(success_ever=True,steps=152)),
    'events.jsonl':dict(type='tool_result',status='completed'),
}
for k,v in files.items():
    (out/k).write_text(json.dumps(v))
""",
                encoding="utf8",
            )
            row = actors.run_episode(worker, code, 4, 0, 5)
            self.assertEqual((row["task"], row["init"], row["steps"]), (4, 0, 152))
            self.assertEqual(row["modules"], ledger.PIN["baseline_sha256"])

    def test_real_result_reader_requires_the_isolated_official_channel(self):
        with tempfile.TemporaryDirectory() as tmp:
            worker = Path(tmp)
            result = dict(
                eval=dict(success_ever=True, steps=138),
                valid=True,
                agent_isolation=dict(netns=True),
                eval_channel="pipe",
            )

            def simulate(command, **kwargs):
                target = worker / command[2] / "t0-i0"
                target.mkdir(parents=True)
                ledger.write(target / "result.json", result)
                ledger.write(target / "source.json", {"a": "b"})
                ledger.write(
                    target / "loaded.json", dict(modules={"a": "b"}, wrist_merge_completed=1, placement_claims=0)
                )
                (target / "events.jsonl").write_text(json.dumps(dict(type="tool_result", status="completed")))

            with patch.object(actors, "call", simulate):
                self.assertTrue(actors.run_episode(worker, "test", 0, 0, 4)["success"])
                result["eval_channel"] = "agent"
                with self.assertRaises(ValueError):
                    actors.run_episode(worker, "test", 0, 0, 4)

    def test_unique_verdict_per_case_and_oracle(self):
        first = probe(2, 0, "claimed_placement_matches_judge")
        checks = distinct_probes([first, dict(first, risk="other"), probe(2, 0)])
        self.assertEqual(len(checks), 2)
        self.assertEqual(checks[0]["risk"].splitlines(), ["check the chosen vessel", "other"])
        row = dict(task=2, init=0, success=False, placement_claims=0)
        self.assertEqual(check_probe(first, row, row), "inconclusive")
        self.assertEqual(check_probe(first, row, dict(row, placement_claims=1)), "failed")
        self.assertEqual(
            check_probe(probe(2, 0, "exercise_wrist_merge"), row, dict(row, wrist_merge_completed=0)), "failed"
        )
        with self.assertRaises(ValueError):
            gained([row, row], [row], [(2, 0)])

    def test_wrong_modules_fail_closed(self):
        row = dict(
            task=0, init=0, success=True, modules={}, receipt="x", steps=2, placement_claims=0, wrist_merge_completed=0
        )
        with self.assertRaises(ValueError):
            campaign.validate(row, (0, 0), {"missing": "hash"})

    def test_public_matrix_reconciles_with_promotion(self):
        with (ledger.HERE / "rounds.csv").open(encoding="utf8") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual([int(r["round"]) for r in rows], list(range(1, 43)))
        for row in rows:
            cases = "".join(row[f"T{t}"] for t in range(5))
            if row["status"] == "interrupted":
                self.assertEqual(row["round"], "41")
                continue
            self.assertRegex(cases, r"^[YN-]{15}$")
            for key, values in (("public", cases), ("train", cases[::3])):
                self.assertEqual(row[key], f"{values.count('Y')}/{len(values.replace('-', ''))}")
        self.assertEqual([r["round"] for r in rows if r["status"] == "promoted"], ["42"])
        for name, n in ledger.PIN["checks"].items():
            self.assertEqual(int(rows[-1][name]), n)
        self.assertEqual([rows[-1][k] for k in ("train", "public", "repeat", "held")], ["5/5", "15/15", "3/3", "5/5"])

    def test_approved_pair_rebuilds_without_touching_the_checkout(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "reconstructed"
            ledger.restore(output)
            self.assertEqual(manifest(output), ledger.PIN["candidate_sha256"])
            with self.assertRaises(FileExistsError):
                ledger.restore(output)


if __name__ == "__main__":
    unittest.main()
