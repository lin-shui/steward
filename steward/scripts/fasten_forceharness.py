#!/usr/bin/env python3
"""Assemble the toy airplane twice in the workshop: open loop, then with force primitives.

Both cases put the same parts on the same table with the same screws and the same driver. The
open-loop case releases each part from 15 mm above its seat and leaves each screw to gravity; the
force case presses the part until it measures contact, holds the requested force and presses each
screw until it engages. ``ForceWorkshop`` does the work; this script writes the comparison: a
summary, a transcript per case and the force traces.

Run on a machine with the Python environment already set up, from this checkout::

    PYTHONPATH=src .venv/bin/python scripts/fasten_forceharness.py --no-render --out var/forceharness/airplane

No robot arm is involved: the invisible grip fixture carries the driver, and the pressing hand is
MuJoCo's external body wrench (see ``steward.ego.force.primitives``). Renders need GL; ``--no-render``
skips them.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=Path('fasten-forceharness'))
    parser.add_argument('--no-render', action='store_true')
    parser.add_argument('--seconds', type=float, default=5.0, help='settling window of the stability check')
    args = parser.parse_args(argv)

    import fasten_demo as demo
    from steward.ego.force import Limits
    from steward.ego.force.workshop import (BASE, GEAR, GEAR_SCREWS, WING, WING_SCREWS,
                                            ForceWorkshop)

    args.out.mkdir(parents=True, exist_ok=True)

    def run_case(blind: bool) -> dict:
        workshop = ForceWorkshop(demo.toy_scene(), Limits(max_force_n=15.0), blind=blind)
        case = 'open-loop' if blind else 'force'
        facts = {'case': case, 'screws': {}}
        try:
            workshop.seat(WING)
            facts['wing_seat'] = workshop.press(WING, 0.8)
            for screw in WING_SCREWS:
                facts['screws'][screw] = workshop.drive(screw, 1.5)
            facts['mass_after_wing'] = workshop.weigh([BASE, WING])
            workshop.flip()
            workshop.seat(GEAR)
            facts['gear_seat'] = workshop.press(GEAR, 1.0)
            for screw in GEAR_SCREWS:
                facts['screws'][screw] = workshop.drive(screw, 1.5)
            facts['mass_after_gear'] = workshop.weigh([BASE, WING, GEAR])
            workshop.upright()
            facts['measure'] = workshop.measure(args.seconds)
            if not args.no_render:
                centre = workshop.sim._entity_pose(BASE)['p']
                for name, azimuth, elevation, distance in (('oblique', 140, -25, 0.55),
                                                           ('side', 90, -8, 0.5)):
                    camera = {'lookat': centre, 'distance': distance, 'azimuth': azimuth,
                              'elevation': elevation}
                    (args.out / f'assembled-{case}-{name}.jpg').write_bytes(
                        workshop.sim.render(camera, width=800, height=600, fmt='jpeg'))
            workshop.harness.write(args.out / f'transcript-{case}.jsonl')
            (args.out / f'traces-{case}.json').write_text(
                json.dumps(workshop.harness.traces, ensure_ascii=False) + '\n')
            return facts
        finally:
            workshop.close()

    reports = [run_case(blind) for blind in (True, False)]
    summary = {}
    for report in reports:
        measure = report['measure']
        summary[report['case']] = {
            'final': {eid: value for eid, value in measure['parts'].items()},
            'tableTop': measure['tableTopZ'],
            'screwsEngaged': measure['screwsEngaged'],
            'drift_m': round(measure['driftM'], 6),
            'goalSatisfied': measure['goal']['satisfied'],
            'goalTotal': measure['goal']['total'],
            'masses': {key: round(report[key]['quantities']['supported_mass']['mean'], 4)
                       for key in ('mass_after_wing', 'mass_after_gear')},
            'screws': {screw: value.get('events', []) for screw, value in report['screws'].items()}}
    (args.out / 'summary.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False) + '\n')
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    force = summary.get('force', {})
    return 0 if force.get('screwsEngaged') == 4 and force.get('goalSatisfied') else 1


if __name__ == '__main__':
    raise SystemExit(main())
