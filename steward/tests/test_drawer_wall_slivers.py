"""Opt-in slivers of an open drawer's side walls are not objects in it."""
import numpy as np

from steward.assets.generators import steward_bot
from steward.ego.estimator import EgoEstimator, Track

FLAG = "STEWARD_DRAWER_WALL_SLIVER_FIX"


def _track(tid, category, pos, size, yaw=0.0, observations=20):
    return Track(id=tid, category_counts={category: 5.0}, pos=np.array(pos, float), var=np.full(3, 1e-4), yaw=yaw,
                 yaw_var=1e-3, size=np.array(size, float), observations=observations, first_seen=0.0, last_seen=0.0)


def _open_cabinet_drawer(*extra):
    """The cabinet on the east wall, its drawer pulled 0.28 m out (box swollen to 0.61 m wide), the bear
    in it, and the two wall slivers the wide camera left there."""
    cabinet = _track("e:11", "cabinet", [2.715, 0.6, 0.41], [0.52, 0.62, 0.8], observations=40)
    table = _track("e:9", "table", [0.6, -0.9, 0.38], [1.2, 0.8, 0.74])
    sideboard = _track("e:21", "sideboard", [-2.756, 0.596, 0.435], [0.5, 1.41, 0.84], observations=40)
    counter = _track("e:16", "counter", [0.0, 2.18, 0.45], [1.87, 0.64, 0.89], observations=40)
    drawer = _track("e:10", "drawer", [2.375, 0.6, 0.66], [0.56, 0.61, 0.23])
    bear = _track("e:41", "teddy_bear", [2.328, 0.586, 0.645], [0.102, 0.069, 0.18], observations=161)
    sliver_a = _track("e:85", "car_body", [2.395, 0.86, 0.665], [0.18, 0.01, 0.08], observations=3)
    sliver_b = _track("e:87", "airplane_fuselage", [2.4, 0.335, 0.665], [0.23, 0.02, 0.08], observations=3)
    est = EgoEstimator(robot_model=steward_bot().to_dict())
    est.tracks = {t.id: t for t in (cabinet, table, sideboard, counter, drawer, bear, sliver_a, sliver_b, *extra)}
    est.odometry = {"x": 1.6, "y": 0.6, "yaw": 0.0}
    est._pulled_open.add(drawer.id)
    return est


def test_wall_slivers_in_an_open_drawer_are_dropped(monkeypatch):
    monkeypatch.delenv(FLAG, raising=False)
    est = _open_cabinet_drawer()
    est._drop_drawer_wall_slivers()  # the step itself; update_rgbd calls it only with the flag
    assert "e:85" not in est.tracks and "e:87" not in est.tracks
    assert "e:41" in est.tracks and "e:10" in est.tracks


def test_items_beside_a_wall_stay(monkeypatch):
    # A pill bottle against the wall (3 cm thin) and a flat sliver across the drawer (not along a wall).
    bottle = _track("e:90", "pill_bottle", [2.40, 0.86, 0.62], [0.04, 0.03, 0.085])
    across = _track("e:91", "unknown", [2.30, 0.86, 0.62], [0.18, 0.01, 0.05], yaw=np.pi / 2)
    middle = _track("e:92", "pistol", [2.40, 0.60, 0.62], [0.18, 0.02, 0.03])
    est = _open_cabinet_drawer(bottle, across, middle)
    est._drop_drawer_wall_slivers()
    assert {"e:90", "e:91", "e:92"} <= set(est.tracks)


def test_a_shut_drawer_is_left_alone(monkeypatch):
    est = _open_cabinet_drawer()
    est._pulled_open.discard("e:10")
    est._pushed_shut.add("e:10")
    est._drop_drawer_wall_slivers()
    assert "e:85" in est.tracks and "e:87" in est.tracks


def test_the_step_runs_only_with_the_flag(monkeypatch):
    import inspect

    src = inspect.getsource(EgoEstimator.update_rgbd)
    assert 'os.environ.get("STEWARD_DRAWER_WALL_SLIVER_FIX") == "1"' in src
