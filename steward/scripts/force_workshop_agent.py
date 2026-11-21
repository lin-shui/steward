#!/usr/bin/env python3
"""Let a frozen model assemble the toy airplane through the Ego API force tools.

The script serves the workshop (``steward.ego.force.workshop``) on a free port, points the robot
``ego`` profile's runtime client at it, and runs ``dsh`` with one operator task. The model sees only
``ego_workshop`` and ``ego_force``: it decides which part to seat, how hard to press and which screw
to drive, and every primitive answers with measured contact force, insertion and carried mass.

Run from this checkout with a key in ``.env``::

    PYTHONPATH=src .venv/bin/python scripts/force_workshop_agent.py --out var/forceharness/agent

The fixture workshop has no arms: a compliant body wrench presses parts and an invisible grip fixture
carries the driver. The assembly physics, contacts and fasteners are the world's.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import threading
from pathlib import Path

BRIEF = (
    "你在一个力控装配车间里操作一台玩具飞机。工作台上只有一个机身、一个机翼、一个起落架、四颗螺丝和一把电动螺丝刀；"
    "车间里的夹具替你拿零件和螺丝刀，你只决定顺序和用多大力。\n"
    "工具只有两个：ego_workshop（state 报告零件位置、螺丝是否拧入、装配进度；seat 把某个零件抬到它的装配位置上方 15mm；"
    "flip 把已拧好机翼的飞机翻成腹面朝上；upright 翻回正立）和 ego_force（press 把刚 seat 的零件压到接触并保持你给的力；"
    "drive 把某颗螺丝立进它所在零件的孔里并压到啮合；weigh 读桌面支撑的装配质量）。\n"
    "力原语会自己决定什么时候停，返回接触力（均值±σ）、行程/插入深度、轴向与侧向力和事件（contact/engaged/timeout 等）；"
    "它们没有\"够不够\"的判断，用返回的物理量决定下一步。用力大小是你要选的：装配小塑料件通常 0.5–2 N 就够。\n"
    "装配顺序按说明书：机翼装到机身顶部（seat 后 press），拧两颗机翼螺丝；然后 flip 翻成腹面朝上，"
    "起落架对准机身底面（seat 后 press），拧两颗起落架螺丝；最后 upright 翻回正立。一次只做一个零件，做完用 weigh 看质量是否增加"
    "（机翼 +0.04kg、起落架 +0.03kg），再进下一步。press 返回里没有 contact 就用 seat 重新就位；"
    "drive 返回 timeout 或没有 engaged 就再压一次，不要连续尝试超过三次。全部完成后用 ego_workshop state 汇报。\n"
    "操作员任务："
)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=Path('var/forceharness/agent'))
    parser.add_argument('--task', default=None, help='operator task; defaults to the workshop task')
    parser.add_argument('--timeout', type=float, default=900.0, help='wall seconds before the model is stopped')
    parser.add_argument('--dry-run', action='store_true', help='serve the workshop and print its state without a model')
    args = parser.parse_args(argv)

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import fasten_demo as demo
    from steward.ego.force import Limits
    from steward.ego.force.workshop import TASK, ForceWorkshop, serve
    from steward.world.chat import load_env_file

    args.out.mkdir(parents=True, exist_ok=True)
    root = Path(__file__).resolve().parents[1]
    workshop = ForceWorkshop(demo.toy_scene(), Limits(max_force_n=15.0))
    server = serve(workshop).start()
    print(f'force workshop: {server.url}', flush=True)
    try:
        if args.dry_run:
            print(json.dumps(workshop.state(), ensure_ascii=False, indent=1))
            return 0
        task = args.task or TASK
        patch = Path(tempfile.mkstemp(prefix='force-workshop-', suffix='.yml')[1])
        # Native presentation: PTC's run_code sandbox cannot start inside this session's sandbox on
        # macOS (nested sandbox-exec is refused), and the workshop tools need no code batching.
        patch.write_text(f"- id: steward-ego-runtime\n  config:\n    endpoint: '{server.url}'\n"
                         f"    owner: force-workshop\n"
                         f"- id: tools\n  config:\n    mode: native\n", encoding='utf-8')
        dsh = root / 'dsh' / 'node_modules' / '.bin' / 'dsh'
        env = os.environ | load_env_file(root / '.env') | {
            'DSH_HOME': str(root / 'var' / 'dsh' / 'robot-1')}
        args_list = [str(dsh), '--profile', 'ego', '--patch', str(patch), '--json', '-']
        log = (args.out / 'session.ndjson').open('w', encoding='utf-8')
        proc = subprocess.Popen(args_list, cwd=str(root / 'var' / 'dsh' / 'robot-1' / 'workspace'),
                                env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                stderr=subprocess.PIPE, text=True, encoding='utf-8',
                                errors='replace', start_new_session=True)
        timed_out = threading.Event()

        def stop() -> None:
            timed_out.set()
            proc.terminate()

        timer = threading.Timer(args.timeout, stop)
        timer.start()
        stderr: list[str] = []
        threading.Thread(target=lambda: stderr.extend(proc.stderr), daemon=True).start()
        try:
            proc.stdin.write(BRIEF + task)
            proc.stdin.close()
            for line in proc.stdout:
                log.write(line)
                log.flush()
                _print_event(line)
            proc.wait(timeout=30)
        finally:
            timer.cancel()
            log.close()
            patch.unlink(missing_ok=True)
        measure = workshop.measure(3.0)
        summary = {'timedOut': timed_out.is_set(), 'exit': proc.returncode,
                   'screwsEngaged': measure['screwsEngaged'],
                   'goalSatisfied': measure['goal']['satisfied'], 'goalTotal': measure['goal']['total'],
                   'goal': measure['goal'], 'parts': measure['parts'],
                   'stderr': ''.join(stderr)[-4000:]}
        (args.out / 'run-summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=1) + '\n')
        print(json.dumps({key: summary[key] for key in ('exit', 'timedOut', 'screwsEngaged',
                                                       'goalSatisfied', 'goalTotal')}, ensure_ascii=False))
        return 0 if summary['screwsEngaged'] == 4 else 1
    finally:
        server.stop()
        workshop.close()


def _print_event(line: str) -> None:
    try:
        event = json.loads(line)
    except json.JSONDecodeError:
        return
    kind = event.get('type')
    if kind == 'text' and event.get('text', '').strip():
        print('MODEL> ' + event['text'].strip()[:1500], flush=True)
    elif kind == 'tool_call':
        payload = json.dumps(event.get('input'), ensure_ascii=False)
        print(f"CALL {event.get('tool')} {payload[:600]}", flush=True)
    elif kind == 'tool_result':
        result = str(event.get('result', '')).replace('\n', ' ')
        print(f"  -> {event.get('status')} {result[:600]}", flush=True)
    elif kind == 'final' and event.get('text', '').strip():
        print('FINAL> ' + event['text'].strip()[:1500], flush=True)


if __name__ == '__main__':
    raise SystemExit(main())
