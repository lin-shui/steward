"""A perceived wall and a perceived object compete only for truth of the same role."""
from types import SimpleNamespace

import pytest

from steward.assets.generators import printed_board
from steward.observer.observer import Observer


def observation(name, category, role, x, size=(0.2, 0.2, 0.2)):
    entity = printed_board(category=category).to_dict()
    entity.update(id=f"e:{name}", role=role)
    entity["pose"]["value"]["p"] = [x, 0.0, 0.0]
    entity["body"]["links"][0]["geometry"]["collision"][0]["size"] = list(size)
    return entity


def truth(name, category, x, size=(0.2, 0.2, 0.2)):
    return {"id": f"w:{name}", "category": category, "env": category == "wall",
            "center": [x, 0.0, 0.0], "size": list(size)}


def observer_with_truth(monkeypatch, targets, on_anomaly=None):
    world = SimpleNamespace(time=10.0, world_state=lambda: {"entities": [], "relations": []})
    observer = Observer(lambda: world, on_anomaly=on_anomaly)
    monkeypatch.setattr(observer, "_ground_truth", lambda robot_id: (targets, None))
    return observer


def ingest(observer, entities, stamp=10.0):
    return observer.ingest("w:robot-1", {"mode": "ego", "entities": entities,
                                        "relations": [], "stamp": stamp})


@pytest.mark.parametrize(("role", "seen", "actual", "hits", "fp", "recall", "accuracy", "walls"), [
    ("environment", "wall", "pill_bottle", 0, 0, 0.0, None, 0),
    ("object", "pill_bottle", "wall", 0, 1, None, None, 0),
    ("environment", "wall", "wall", 0, 0, None, None, 1),
    ("object", "cup", "cup", 1, 0, 1.0, 1.0, 0),
    ("object", "bowl", "cup", 1, 0, 1.0, 0.0, 0),
])
def test_same_position_matches_only_within_a_role(monkeypatch, role, seen, actual, hits,
                                                  fp, recall, accuracy, walls):
    observer = observer_with_truth(monkeypatch, [truth("target", actual, 0)])
    result = ingest(observer, [observation("seen", seen, role, 0)])
    assert result["falsePositives"] == fp
    assert result["matchedObjects"] == hits
    assert result["recall"] == recall
    assert result["categoryAccuracy"] == accuracy
    assert result["wallsMatched"] == walls
    assert result["matches"] == ({"e:seen": "w:target"} if hits or walls else {})


def test_a_wall_cannot_take_the_bottles_match(monkeypatch):
    observer = observer_with_truth(monkeypatch, [truth("bottle", "pill_bottle", 0),
                                                truth("wall", "wall", -0.35)])
    result = ingest(observer, [observation("wall", "wall", "environment", -0.08),
                               observation("bottle", "pill_bottle", "object", 0.30)])
    assert result["matches"] == {"e:bottle": "w:bottle", "e:wall": "w:wall"}
    assert result["wallsMatched"] == result["matchedObjects"] == 1
    assert result["recall"] == result["categoryAccuracy"] == 1.0
    assert result["falsePositives"] == 0
    assert result["maxPositionErrorM"] == pytest.approx(0.30)


def test_report_max_recall_uses_only_defined_scores(monkeypatch):
    targets = [truth("wall", "wall", 0)]
    observer = observer_with_truth(monkeypatch, targets)
    ingest(observer, [observation("wall", "wall", "environment", 0)])
    report = observer.report()["w:robot-1"]
    assert report["latest"]["recall"] is None
    assert report["maxRecall"] is None

    targets.extend([truth("cup", "cup", 1), truth("bottle", "pill_bottle", 2)])
    ingest(observer, [])
    assert observer.report()["w:robot-1"]["maxRecall"] == 0.0

    ingest(observer, [observation("cup", "cup", "object", 1)])
    assert observer.report()["w:robot-1"]["maxRecall"] == 0.5

    ingest(observer, [])
    report = observer.report()["w:robot-1"]
    assert report["latest"]["recall"] == 0.0
    assert report["maxRecall"] == 0.5

    targets.clear()
    ingest(observer, [])
    report = observer.report()["w:robot-1"]
    assert report["latest"]["recall"] is None
    assert report["maxRecall"] == 0.5


def test_report_distinguishes_rejected_frames_from_frames_without_objects(monkeypatch):
    observer = observer_with_truth(monkeypatch, [truth("wall", "wall", 0)])
    wall = observation("wall", "wall", "environment", 0)
    ingest(observer, [dict(wall, id="w:wall")])
    report = observer.report()["w:robot-1"]
    assert report["leaks"] == 1
    assert report["latest"] is None
    assert report["maxRecall"] is None

    ingest(observer, [wall])
    report = observer.report()["w:robot-1"]
    assert report["latest"]["recall"] is None
    assert report["maxRecall"] is None


def test_only_matched_objects_contribute_to_quality_metrics(monkeypatch):
    observer = observer_with_truth(monkeypatch, [truth("cup", "cup", 0),
                                                truth("bottle", "pill_bottle", 2)])
    wall = observation("wall", "wall", "environment", 2.08, (3.6, 0.05, 1.6))
    cup = observation("cup", "cup", "object", 0.05, (0.3, 0.3, 0.2))
    # A 5 cm error with 5 cm standard deviation is one unit of squared normalized error.
    cup["pose"]["unc"] = {"kind": "gaussian", "cov": [0.0025 if i % 7 == 0 else 0.0 for i in range(36)]}
    wall["pose"]["unc"] = cup["pose"]["unc"]
    result = ingest(observer, [wall, cup])
    assert result["matches"] == {"e:cup": "w:cup"}
    assert result["matchedObjects"] == 1 and result["falsePositives"] == 0
    assert result["recall"] == 0.5 and result["categoryAccuracy"] == 1.0
    assert result["meanPositionErrorM"] == result["maxPositionErrorM"] == 0.05
    assert result["meanSizeErrorM"] == 0.0
    assert result["meanNees3"] == 1.0


@pytest.mark.parametrize(("length", "age", "real_box", "expected"), [
    (1.0, 0.0, False, True),
    (0.99, 0.0, False, False),
    (1.0, 6.0, False, False),
    (1.0, 0.0, True, False),
])
def test_a_box_beside_a_wall_uses_its_own_match_for_phantom_alerts(
        monkeypatch, length, age, real_box, expected):
    size = (length, 0.5, 0.5)
    targets = [truth("wall", "wall", 0.1, (0.1, 3.0, 2.0))]
    if real_box:
        targets.append(truth("box", "box", 0, size))
    reports = []
    observer = observer_with_truth(monkeypatch, targets, lambda robot, fault: reports.append(fault["key"]))
    box = observation("box", "box", "object", 0, size)
    for frame, stamp in enumerate((10.0, 11.0, 12.0, 13.0), 1):
        box["pose"]["t"] = stamp - age
        result = ingest(observer, [box], stamp)
        assert [a["key"] for a in result.get("anomalies", [])] == (["phantom:e:box"] if expected else [])
        assert reports == (["phantom:e:box"] if expected and frame >= 3 else [])


def test_match_continuity_reports_interruptions_recoveries_and_direct_switches(monkeypatch):
    observer = observer_with_truth(monkeypatch, [truth("drawer", "drawer", 0), truth("pill", "pill_bottle", 2)])
    for frame, track in enumerate((None, "a", "a", None, None, "b", "c", None, "c")):
        observer._sim().time = frame * 0.25
        ingest(observer, [observation(track, "drawer", "object", 0)] if track else [])

    report = observer.report(continuity=True)["w:robot-1"]
    assert report["matchContinuity"] == [
        {"frame": frame, "t": frame * 0.25, "target": "w:drawer", "kind": kind, "from": old, "to": new}
        for frame, kind, old, new in [
            (3, "interrupted", "e:a", None),
            (5, "recovered", "e:a", "e:b"),
            (6, "switched", "e:b", "e:c"),
            (7, "interrupted", "e:c", None),
            (8, "recovered", "e:c", "e:c"),
        ]
    ]
    assert "matchContinuity" not in observer.report()["w:robot-1"]


def test_unscored_snapshot_breaks_continuity_even_during_an_interruption(monkeypatch):
    observer = observer_with_truth(monkeypatch, [truth("cup", "cup", 0)])
    a = observation("a", "cup", "object", 0)
    b = observation("b", "cup", "object", 0)
    invalid = dict(a, id="w:leak")
    for entities in ([a], [invalid], [b], [], [invalid], [a]):
        ingest(observer, entities)
    assert observer.report(continuity=True)["w:robot-1"]["matchContinuity"] == [
        {"frame": 1, "t": 10.0, "kind": "unscored"},
        {"frame": 3, "t": 10.0, "target": "w:cup", "kind": "interrupted", "from": "e:b", "to": None},
        {"frame": 4, "t": 10.0, "kind": "unscored"},
    ]


def test_interruption_through_end_of_history_has_no_recovery_or_boundary(monkeypatch):
    observer = observer_with_truth(monkeypatch, [truth("wall", "wall", 0)])
    for entities in ([observation("a", "wall", "environment", 0)], [], []):
        ingest(observer, entities)
    assert observer.report(continuity=True)["w:robot-1"]["matchContinuity"] == [
        {"frame": 1, "t": 10.0, "target": "w:wall", "kind": "interrupted", "from": "e:a", "to": None}
    ]


def test_first_match_and_stable_match_leave_the_event_list_empty(monkeypatch):
    observer = observer_with_truth(monkeypatch, [truth("cup", "cup", 0), truth("pill", "pill_bottle", 2)])
    cup = observation("cup", "cup", "object", 0)
    for entities in ([], [cup], [cup]):
        ingest(observer, entities)
    assert observer.report(continuity=True)["w:robot-1"]["matchContinuity"] == []
