"""Opt-in, STEWARD_FASTENED_PARTS_FIX=1: a welded screw fastens only a part
it stands in by one of that part's own holes (toy-assembly phase0)."""

from __future__ import annotations

from types import SimpleNamespace

from steward.ego.estimator import screw_holes
from steward.ego.runtime import EgoRuntime


def _ent(eid, cat, p, q=(1.0, 0.0, 0.0, 0.0)):
    return SimpleNamespace(id=eid, category=SimpleNamespace(value=cat),
                           pose=SimpleNamespace(value={"p": list(p), "q": list(q)}))


def _es(*ents):
    by = {e.id: e for e in ents}
    return SimpleNamespace(find=by.get, entities=list(ents))


def _rt():
    return SimpleNamespace(esim=SimpleNamespace(_screw_holes=lambda e: screw_holes(e.category.value)))


def test_a_wing_screw_fastens_the_wing_and_fuselage_but_not_the_gear():
    # The fuselage upright on the table, the wing on its top holes, the welded wing screw e:11
    # in wing_0 / mount_0; the landing gear e:24 under the belly at the gear holes, 2 cm along x.
    fus = _ent("e:20", "airplane_fuselage", (-0.95, -0.70, 0.7825))
    wing = _ent("e:17", "airplane_wing", (-0.93, -0.700, 0.8125))
    gear = _ent("e:24", "airplane_landing_gear", (-0.95, -0.70, 0.7725))
    screw = _ent("e:11", "toy_screw", (-0.93, -0.688, 0.825))
    es, rt = _es(fus, wing, gear, screw), _rt()
    assert EgoRuntime._fastens_part(rt, es, "e:20", "e:11") is True
    assert EgoRuntime._fastens_part(rt, es, "e:17", "e:11") is True
    assert EgoRuntime._fastens_part(rt, es, "e:24", "e:11") is False


def test_a_gear_screw_fastens_the_gear_and_an_unknown_track_is_left_to_the_record():
    gear = _ent("e:24", "airplane_landing_gear", (0.0, 0.0, 0.7625))
    screw = _ent("e:30", "toy_screw", (0.0, 0.012, 0.775))
    loose = _ent("e:25", "airplane_landing_gear", (0.3, 0.0, 0.7625))  # resting nearby, no screw in it
    es, rt = _es(gear, screw, loose), _rt()
    assert EgoRuntime._fastens_part(rt, es, "e:24", "e:30") is True
    assert EgoRuntime._fastens_part(rt, es, "e:25", "e:30") is False
    assert EgoRuntime._fastens_part(rt, es, "e:99", "e:30") is None
