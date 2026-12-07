"""Operator chat: World Harness and Ego Harness turns, and exclusive robot control."""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import pytest

from steward.assets.generators import steward_bot
from steward.authoring.robot_tests import ROBOT_TESTS
from steward.authoring.service import AuthoringService
from steward.ego.identity import EgoIdentity, EgoTarget
from steward.ego.skill_catalog import PUBLIC_SKILLS
from steward.ego.runtime import EgoRuntime, RobotLink
from steward.net import HttpError, JsonServer, call
from steward.world.chat import ChatConfig, HarnessChat, capabilities_digest, robot_brief
from steward.world.server import StewardHost

EVENTS = [
    {"type": "session", "sessionId": "session-1"},
    {"type": "tool_call", "callId": "c1", "tool": "some_tool", "input": {"action": "x"}},
    {"type": "tool_result", "callId": "c1", "status": "completed", "result": "{\"ok\": true}"},
    {"type": "text", "text": "完成"},
    {"type": "final", "sessionId": "session-1", "text": "完成"},
]


def _launcher(tmp_path, body: str) -> Path:
    """An executable stand-in for the DSH launcher that runs the Python ``body``: a sh wrapper, or on
    Windows a cmd wrapper as npm generates there."""
    script = tmp_path / "fake_dsh.py"
    script.write_text("import os, shutil, sys, time\n" + body, encoding="utf-8")
    if os.name == "nt":
        launcher = tmp_path / "dsh.CMD"
        launcher.write_text(f'@"{sys.executable}" "{script}" %*\r\n', encoding="utf-8")
    else:
        launcher = tmp_path / "dsh"
        launcher.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{script}" "$@"\n', encoding="utf-8")
        launcher.chmod(0o755)
    return launcher


def _fake_dsh(tmp_path):
    """A stand-in launcher that records argv, stdin and the patch overlay, then prints run events."""
    lines = "\n".join(json.dumps(e, ensure_ascii=False) for e in EVENTS)
    return _launcher(tmp_path, (
        "home = os.environ['DSH_HOME']\n"
        "args = sys.argv[1:]\n"
        "if '--patch' in args:\n"
        "    shutil.copy(args[args.index('--patch') + 1], os.path.join(home, 'patch.yml'))\n"
        "with open(os.path.join(home, 'argv'), 'a', encoding='utf-8') as fh:\n"
        "    fh.write(''.join(a + '\\n' for a in args) + '\\n')\n"
        "with open(os.path.join(home, 'stdin'), 'w', encoding='utf-8') as fh:\n"
        "    fh.write(sys.stdin.buffer.read().decode('utf-8'))\n"
        "with open(os.path.join(home, 'cwd'), 'w', encoding='utf-8') as fh:\n"
        "    fh.write(os.getcwd())\n"
        f"sys.stdout.buffer.write({lines!r}.encode('utf-8') + b'\\n')\n"))


def _home(tmp_path, name: str, profile: str):
    home = tmp_path / name
    (home / "profiles" / profile).mkdir(parents=True)
    return home


def _wait_idle(chat: HarnessChat, key: str, timeout: float = 10.0) -> None:
    deadline = time.time() + timeout
    while chat.agents[key].busy and time.time() < deadline:
        time.sleep(0.02)
    assert not chat.agents[key].busy


def test_a_robot_ego_api_answering_an_unexpected_shape_does_not_break_the_chat_state(tmp_path):
    """The console polls /console/chat continuously; a malformed robot answer must be absorbed.

    Only "active" is read from /ego/alerts, and any answer without it (an older or different
    Ego API, a proxy error page) raised out of the poll and took the whole chat endpoint down.
    """
    api = JsonServer({("GET", "/ego/alerts"): lambda q, b: {"alerts": []}}).start()
    try:
        robot = _home(tmp_path, "robot-1", "ego")
        chat = HarnessChat(ChatConfig(dsh=_fake_dsh(tmp_path), cwd=tmp_path, env_file=tmp_path / ".env",
                                      robot_home=robot, ego_api=api.url),
                           lambda: "http://127.0.0.1:7999")
        state = chat.state()
        assert state["agents"]["robot"]["alerts"] == []
    finally:
        api.stop()


def test_world_chat_keeps_its_session_and_targets_this_hosts_wca(tmp_path):
    world = _home(tmp_path, "world", "world-task")
    chat = HarnessChat(ChatConfig(dsh=_fake_dsh(tmp_path), cwd=tmp_path, env_file=tmp_path / ".env", world_home=world),
                       lambda: "http://127.0.0.1:7999")
    chat.send("world", "把杯子放到桌子上")
    _wait_idle(chat, "world")
    chat.send("world", "再放回去")
    _wait_idle(chat, "world")
    state = chat.state()
    assert [m["role"] for m in state["messages"]] == ["user", "tool", "assistant", "user", "tool", "assistant"]
    assert {m["agent"] for m in state["messages"]} == {"world"}
    assert state["messages"][1]["status"] == "completed" and state["agents"]["world"]["sessionId"] == "session-1"
    turns = (world / "argv").read_text(encoding="utf-8").split("\n\n")
    assert "--session-id" not in turns[0] and "--session-id\nsession-1" in turns[1]
    assert "http://127.0.0.1:7999" in (world / "patch.yml").read_text(encoding="utf-8")
    assert (world / "stdin").read_text(encoding="utf-8").startswith("操作员请求：")
    assert chat.state(since=state["messages"][-1]["id"])["messages"] == []
    assert not state["agents"]["robot"]["available"]


def test_robot_chat_takes_control_for_the_turn_and_gives_it_back(tmp_path):
    robot = _home(tmp_path, "robot-1", "ego")
    library = robot / "steward-capabilities"
    library.mkdir()
    (library / "flip_flat_objects_face_up.json").write_text(json.dumps({
        "name": "flip_flat_objects_face_up", "layer": "skill", "status": "verified",
        "description": "Inspects flat objects and flips face-down ones picture side up.",
    }), encoding="utf-8")
    calls = []

    def control(q, b):
        calls.append(b["action"])
        assert b["owner"] == "operator"
        return {"owner": "operator" if b["action"] == "acquire" else None}

    identity = EgoIdentity.create("w:robot-1", "steward-bot", skills=PUBLIC_SKILLS,
                                  head_recording=True, prediction=True)
    routes = {("POST", "/ego/control"): control, ("GET", "/ego/control"): lambda q, b: {"owner": None}}
    identity.add_routes(routes)
    ego = JsonServer(routes).start()
    try:
        chat = HarnessChat(ChatConfig(dsh=_fake_dsh(tmp_path), cwd=tmp_path, env_file=tmp_path / ".env",
                                      robot_home=robot), lambda: "unused")
        chat.bind_robot(EgoTarget(ego.url, identity))
        chat.send("robot", "把杯子放到餐桌上")
        _wait_idle(chat, "robot")
    finally:
        ego.stop()
    assert calls == ["acquire", "release"]
    patch = (robot / "patch.yml").read_text(encoding="utf-8")
    assert "steward-ego-runtime" in patch and ego.url in patch and "owner: operator" in patch
    cwd = Path((robot / "cwd").read_text(encoding="utf-8"))
    assert cwd.parts[-2:] == ("robot-1", "workspace"), "the robot runs in its empty workspace"
    stdin = (robot / "stdin").read_text(encoding="utf-8")
    assert stdin.startswith("你是家用服务机器人") and "World State" not in stdin
    assert "Steward 单手" in stdin and "充分利用这一只手" in stdin
    assert "flip_flat_objects_face_up（skill，verified）" in stdin
    assert stdin.endswith("\n\n操作员任务：把杯子放到餐桌上"), "the capability list precedes the instruction marker"
    assert "interiorSpread" in stdin and "相关系数" in stdin
    assert "单手" not in robot_brief(None)
    assert capabilities_digest(None) == "" and capabilities_digest(tmp_path / "empty") == ""
    assert [m["agent"] for m in chat.state()["messages"]] == ["robot"] * 3


@pytest.mark.parametrize("bound", [False, True], ids=["standalone", "bound-runtime"])
def test_stopping_a_robot_turn_ends_the_run_and_releases_control(tmp_path, bound):
    robot = _home(tmp_path, "robot-1", "ego")
    script = _launcher(tmp_path, "sys.stdin.read()\nprint('{\"type\": \"session\", \"sessionId\": \"s-1\"}', flush=True)\ntime.sleep(30)\n")
    calls = []

    identity = EgoIdentity.create("w:bench", "agilex-usd", skills=("pick",))
    ego = _robot_ego(calls, (lambda: identity) if bound else None)
    try:
        chat = HarnessChat(ChatConfig(dsh=script, cwd=tmp_path, env_file=tmp_path / ".env", robot_home=robot,
                                      ego_api=None if bound else ego.url), lambda: "unused")
        if bound:
            chat.bind_robot(EgoTarget(ego.url, identity))
        chat.send("robot", "去拿椅子")
        deadline = time.time() + 5
        while chat.agents["robot"].session_id is None and time.time() < deadline:
            time.sleep(0.02)
        started = time.time()
        assert chat.cancel("robot") == {"stopped": True}
        _wait_idle(chat, "robot")
        assert time.time() - started < 5
    finally:
        ego.stop()
    assert calls == ["acquire", "stop", "release"]
    roles = [m["role"] for m in chat.state()["messages"]]
    assert "system" in roles and "error" not in roles
    assert chat.cancel("robot") == {"stopped": False}


def test_robot_wait_reports_llm_then_run_code_then_llm_again(tmp_path):
    """The console progress bar needs a live wait kind while the turn is busy."""
    robot = _home(tmp_path, "robot-1", "ego")
    gate = tmp_path / "gate"
    script = _launcher(tmp_path, (
        "import json\n"
        "sys.stdin.read()\n"
        "print(json.dumps({'type': 'session', 'sessionId': 's-1'}), flush=True)\n"
        "time.sleep(0.15)\n"
        "print(json.dumps({'type': 'tool_call', 'callId': 'c1', 'tool': 'run_code',"
        " 'input': {'description': 'inspect pieces'}}), flush=True)\n"
        f"open({str(gate)!r}, 'w').write('run')\n"
        "time.sleep(0.2)\n"
        "print(json.dumps({'type': 'tool_result', 'callId': 'c1', 'status': 'completed',"
        " 'result': 'ok'}), flush=True)\n"
        "time.sleep(0.15)\n"
        "print(json.dumps({'type': 'final', 'sessionId': 's-1', 'text': 'done'}), flush=True)\n"))
    ego = JsonServer({("POST", "/ego/control"): lambda q, b: {"owner": None},
                      ("GET", "/ego/control"): lambda q, b: {"owner": None}}).start()
    try:
        chat = HarnessChat(ChatConfig(dsh=script, cwd=tmp_path, env_file=tmp_path / ".env",
                                      robot_home=robot, ego_api=ego.url), lambda: "unused")
        chat.send("robot", "看一眼桌面")
        wait = chat.state()["agents"]["robot"]["wait"]
        assert wait and wait["kind"] == "llm" and isinstance(wait["since"], float)
        deadline = time.time() + 5
        while not gate.exists() and time.time() < deadline:
            time.sleep(0.02)
        assert gate.exists()
        wait = chat.state()["agents"]["robot"]["wait"]
        assert wait["kind"] == "run_code" and wait["tool"] == "run_code" and wait["detail"] == "inspect pieces"
        while (chat.state()["agents"]["robot"].get("wait") or {}).get("kind") != "llm" and time.time() < deadline:
            time.sleep(0.02)
        assert chat.state()["agents"]["robot"]["wait"]["kind"] == "llm"
        _wait_idle(chat, "robot")
    finally:
        ego.stop()
    assert chat.state()["agents"]["robot"]["wait"] is None


def _recording_dsh(tmp_path):
    """A stand-in launcher that records each turn (resumed or not, its stdin), prints a session and,
    for a task marked ⏳, keeps running until stopped."""
    return _launcher(tmp_path, (
        "import json\n"
        "args = sys.argv[1:]\n"
        "text = sys.stdin.buffer.read().decode('utf-8')\n"
        "with open(os.path.join(os.environ['DSH_HOME'], 'turns'), 'a', encoding='utf-8') as fh:\n"
        "    fh.write(json.dumps({'resumed': '--session-id' in args, 'text': text}) + '\\n')\n"
        "print(json.dumps({'type': 'session', 'sessionId': 's-1'}), flush=True)\n"
        "if text.endswith('⏳'):\n"
        "    time.sleep(30)\n"))


def _turns(home: Path) -> list[dict]:
    return [json.loads(line) for line in (home / "turns").read_text(encoding="utf-8").splitlines()]


def _robot_ego(calls: list, identity=None) -> JsonServer:
    routes = {("POST", "/ego/control"): lambda q, b: calls.append(b["action"]) or {"owner": None},
              ("GET", "/ego/control"): lambda q, b: {"owner": None},
              ("POST", "/skill/stop"): lambda q, b: calls.append("stop") or {"stopped": None}}
    if identity is not None:
        identity().add_routes(routes)
    return JsonServer(routes).start()


@pytest.mark.parametrize("embodiment", ["agilex-usd", "cobot-magic", "unregistered-twin"])
def test_brief_describes_the_bound_body_and_only_advertised_controls(embodiment):
    identity = EgoIdentity.create("w:alternate", embodiment, skills=("pick",), arms=("R",))
    brief = robot_brief(identity)
    assert "机器人 alternate" in brief and "Steward 单手" not in brief
    assert "当前运行时技能：pick" in brief and "可选值：R" in brief
    assert "ego_predict" not in brief and "head_camera" not in brief and "drive_screw" not in brief
    if embodiment == "unregistered-twin":
        assert "本体：" not in brief
    else:
        assert "AgileX" in brief


def test_switching_robot_changes_control_endpoint_prompt_and_session(tmp_path):
    from steward.embodiments import describe

    robot = _home(tmp_path, "operator", "ego")
    config = ChatConfig(dsh=_fake_dsh(tmp_path), cwd=tmp_path, env_file=tmp_path / ".env", robot_home=robot)
    host = StewardHost(tmp_path, run_dir=tmp_path / "run", chat=config)
    first = EgoIdentity.create("w:kitchen", "steward-bot", skills=PUBLIC_SKILLS,
                               head_recording=True, prediction=True)
    second = EgoIdentity.create("w:bench", "agilex-usd", skills=("pick",), arms=("L", "R"), prediction=True)
    host.embodiments = {first.robot_id: describe(first.embodiment), second.robot_id: describe(second.embodiment)}
    first_calls, second_calls = [], []
    first_api = _robot_ego(first_calls, lambda: first)
    second_api = _robot_ego(second_calls, lambda: second)
    chat = host.chat
    try:
        with pytest.raises(HttpError, match="expected 'w:kitchen'"):
            host.attach_ego_api(first.robot_id, second_api.url)

        host.attach_ego_api(second.robot_id, second_api.url)
        host.attach_ego_api(first.robot_id, first_api.url)
        chat.send("robot", "收拾餐桌")
        _wait_idle(chat, "robot")
        assert chat.state()["agents"]["robot"]["label"] == "kitchen"
        assert "Steward 单手" in (robot / "stdin").read_text(encoding="utf-8")
        assert EgoTarget(first_api.url, first).task_url in (robot / "patch.yml").read_text(encoding="utf-8")
        assert chat.turn_status("robot")[-1] == "session-1"

        host.detach_ego_api(first.robot_id)
        assert chat.turn_status("robot")[-1] is None
        chat.send("robot", "拿起零件")
        _wait_idle(chat, "robot")
        assert chat.state()["agents"]["robot"]["label"] == "bench"
        brief = (robot / "stdin").read_text(encoding="utf-8")
        assert "AgileX USD 双 Piper" in brief and "Steward 单手" not in brief
        old_url = EgoTarget(second_api.url, second).task_url
        assert old_url in (robot / "patch.yml").read_text(encoding="utf-8")
        assert "--session-id" not in (robot / "argv").read_text(encoding="utf-8")
        assert first_calls == second_calls == ["acquire", "release"]

        second = EgoIdentity.create(second.robot_id, second.embodiment, skills=second.skills,
                                    arms=second.arms, prediction=second.prediction)
        root_routes = {(method, path): handler for (method, path), handler in second_api.routes.items()
                       if not path.startswith("/instance/")}
        second.add_routes(root_routes)
        second_api.routes = root_routes
        with pytest.raises(HttpError, match="no route"):
            call("POST", f"{old_url}/skill/stop", {})
        chat.send("robot", "继续")
        _wait_idle(chat, "robot")
        assert "identity or capabilities changed" in chat.turn_status("robot")[1]
        assert second_calls == ["acquire", "release"]
        host.attach_ego_api(second.robot_id, second_api.url)
        assert chat.turn_status("robot")[-1] is None
        chat.send("robot", "重新开始")
        _wait_idle(chat, "robot")
        assert second_calls == ["acquire", "release"] * 2
    finally:
        first_api.stop()
        second_api.stop()
        host.stop()


def test_a_task_given_anew_stops_the_running_turn_and_starts_a_new_conversation(tmp_path):
    robot = _home(tmp_path, "robot-1", "ego")
    calls = []
    ego = _robot_ego(calls)
    try:
        chat = HarnessChat(ChatConfig(dsh=_recording_dsh(tmp_path), cwd=tmp_path, env_file=tmp_path / ".env",
                                      robot_home=robot, ego_api=ego.url), lambda: "unused")
        chat.send("robot", "收拾餐桌⏳")
        deadline = time.time() + 5
        while chat.agents["robot"].session_id is None and time.time() < deadline:
            time.sleep(0.02)
        chat.assign("robot", "把拼图拼好")
        _wait_idle(chat, "robot")
    finally:
        ego.stop()
    turns = _turns(robot)
    assert [t["resumed"] for t in turns] == [False, False], "the new task opens a new conversation"
    assert turns[1]["text"].startswith("你是当前连接的机器人") and turns[1]["text"].endswith("把拼图拼好")
    assert calls == ["acquire", "stop", "release", "acquire", "release"]


@pytest.mark.parametrize("scenario_name", ["phase0-kitchen", "phase0-chores", "test-pack-through-gate"])
def test_the_host_gives_the_scenario_task_to_the_robot_whenever_an_episode_loads_or_resets(
    kitchen_root, tmp_path, scenario_name,
):
    from concurrent.futures import ThreadPoolExecutor

    robot = _home(tmp_path, "robot-1", "ego")
    calls = []
    root = kitchen_root
    builtin_test = ROBOT_TESTS.get(scenario_name)
    if builtin_test is not None:
        root = tmp_path / "world"
        authoring = AuthoringService(root)
        authoring.ensure_scenario(scenario_name)
        path = root / "scenarios" / f"{scenario_name}.json"
        record = json.loads(path.read_text(encoding="utf-8"))
        authoring.save_scenario({**record, "task": "旧版任务"})
    identity = EgoIdentity.create("w:robot-1", "steward-bot", skills=PUBLIC_SKILLS,
                                  head_recording=True, prediction=True)
    ego = _robot_ego(calls, lambda: identity)

    def over_wca(host: StewardHost, body: dict) -> dict:
        with ThreadPoolExecutor(max_workers=1) as executor:
            response = executor.submit(call, "POST", f"{host.wca.url}/wca/episode", body)
            while not response.done():
                host.pump(0.05)
            out = response.result()
        _wait_idle(host.chat, "robot")
        return out

    def host(dispatch: bool) -> StewardHost:
        config = ChatConfig(dsh=_recording_dsh(tmp_path), cwd=tmp_path, env_file=tmp_path / ".env",
                            robot_home=robot)
        result = StewardHost(root, scenario=scenario_name, run_dir=tmp_path, chat=config, dispatch_task=dispatch)
        result.attach_ego_api(identity.robot_id, ego.url)
        return result.start()

    try:
        quiet = host(False)
        try:
            over_wca(quiet, {"action": "load", "scenario": scenario_name})
        finally:
            quiet.stop()
        assert not (robot / "turns").exists(), "without dispatch_task the robot waits for the operator"
        steward = host(True)
        try:
            task = steward.scenario["task"]
            if builtin_test is not None:
                assert task == builtin_test.task
            over_wca(steward, {"action": "load", "scenario": scenario_name})
            before = [m["text"] for m in steward.chat.state()["messages"]]
            over_wca(steward, {"action": "reset"})
            after = [m["text"] for m in steward.chat.state()["messages"]]
        finally:
            steward.stop()
    finally:
        ego.stop()
    turns = _turns(robot)
    assert [t["resumed"] for t in turns] == [False, False], "each episode starts a new conversation"
    assert all(t["text"].replace("\r\n", "\n").endswith(task) for t in turns)
    assert calls == ["acquire", "release"] * 2
    assert after.count(task) == 1 and len(after) < len(before) + 2, "a reset empties the transcript before the new task"


def test_a_turn_ended_by_the_budget_reports_a_designed_stop_not_a_failure(tmp_path):
    """A launcher with unread input cannot block the turn budget. A budget stop produces a system
    message without a failure alert even when the process exits with a nonzero status."""
    script = _launcher(tmp_path, "time.sleep(30)\n")
    calls = []

    def control(q, b):
        calls.append(b["action"])
        return {"owner": None}

    ego = JsonServer({("POST", "/ego/control"): control, ("GET", "/ego/control"): lambda q, b: {"owner": None}}).start()
    try:
        chat = HarnessChat(ChatConfig(dsh=script, cwd=tmp_path, env_file=tmp_path / ".env", robot_home=_home(tmp_path, "robot-1", "ego"),
                                      ego_api=ego.url, timeout_s=0.4), lambda: "unused")
        chat.send("robot", "慢慢来" + "x" * (1024 * 1024))
        _wait_idle(chat, "robot")
    finally:
        ego.stop()
    roles = [m["role"] for m in chat.state()["messages"]]
    assert "error" not in roles
    assert any("回合预算" in m["text"] for m in chat.state()["messages"])


def test_shuttle_pauses_while_an_operator_controls_the_robot():
    from steward.mission import _wait_for_control

    owners = iter(["operator", "operator", None])
    api = JsonServer({("GET", "/ego/control"): lambda q, b: {"owner": next(owners)}}).start()
    waits = []
    try:
        _wait_for_control(api.url, waits.append, poll_s=0.01)
    finally:
        api.stop()
    assert waits == ["operator"]


def test_ego_runtime_control_blocks_other_clients_until_released(kitchen_root, tmp_path):
    host = StewardHost(kitchen_root, scenario="phase0-kitchen", run_dir=tmp_path)
    runtime = EgoRuntime(RobotLink(host.robot_servers["w:robot-1"].url), steward_bot().to_dict())
    try:
        runtime._poll_once()
        assert runtime.acquire_control("operator") == {"owner": "operator"}
        with pytest.raises(PermissionError, match="controlled by operator"):
            runtime.explore()
        with pytest.raises(PermissionError, match="controlled by operator"):
            runtime.run("rcpt-x")
        with pytest.raises(KeyError):
            runtime.run("rcpt-x", owner="operator")
        with pytest.raises(PermissionError, match="already controlled"):
            runtime.acquire_control("someone-else")
        runtime.release_control("someone-else")
        assert runtime.control() == {"owner": "operator"}
        runtime.release_control("operator")
        assert runtime.control() == {"owner": None}
        with pytest.raises(KeyError):
            runtime.run("rcpt-x")
    finally:
        runtime.executor.cancel()
        host.stop()
