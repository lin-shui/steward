"""Fit a SAM screw board from raised depth points when the mask extends onto the table."""

from __future__ import annotations

import math

import numpy as np


def _cloud(centre, yaw, rng, table_pad=0.05, table_yaw=None):
    """Board top 1.8 cm above the surrounding table, with table points in the same mask."""
    c, s = math.cos(yaw), math.sin(yaw)
    u, v = np.meshgrid(np.arange(-0.14, 0.14, 0.005), np.arange(-0.10, 0.10, 0.005))
    top = np.stack([u.ravel(), v.ravel()], 1)
    board = centre + top @ np.array([[c, s], [-s, c]])
    ty = yaw + math.pi / 2 if table_yaw is None else table_yaw
    tc, ts = math.cos(ty), math.sin(ty)
    a, b = np.meshgrid(np.arange(-0.165, 0.165, 0.006), np.arange(-0.16, 0.16, 0.006))
    apron = np.stack([a.ravel(), b.ravel()], 1)
    apron = centre + np.array([0.01, -0.012]) + apron @ np.array([[tc, ts], [-ts, tc]])
    inside = np.abs((apron - centre) @ np.array([c, s])) <= 0.14
    inside &= np.abs((apron - centre) @ np.array([-s, c])) <= 0.10
    apron = apron[~inside]
    z0 = 0.751
    pts = np.vstack([np.c_[board, np.full(len(board), z0 + 0.018)], np.c_[apron, np.full(len(apron), z0 + 0.001)]])
    return pts + rng.normal(0, 0.002, pts.shape)


def _track(pts, size, yaw, label="screw_board"):
    from steward.ego.estimator import Track, _voxelize
    t = Track(id="e:6", category_counts={"puzzle_piece": 20.0}, pos=np.array([-0.04, -0.66, 0.765]),
              var=np.full(3, 1e-5), yaw=yaw, yaw_var=1e-4, size=np.array(size, float), observations=60,
              first_seen=0.0, last_seen=0.0, existence=1.0, label=label)
    t.voxels = _voxelize(pts)
    return t


def test_the_prior_fit_finds_the_board_inside_a_merged_square_mask():
    from steward.ego.estimator import _board_prior_fit, _points, _voxelize
    rng = np.random.default_rng(0)
    for yaw in (0.177, -0.6, 1.2):
        true_c = np.array([-0.0478, -0.665])
        pts = _points(_voxelize(_cloud(true_c, yaw, rng)))
        centre, fy = _board_prior_fit(pts, (0.28, 0.20), yaw + math.pi / 2)
        assert float(np.hypot(*(centre - true_c))) < 0.008
        assert abs(math.remainder(fy - yaw, math.pi)) < math.radians(2.5)


def test_with_the_flag_the_square_board_box_takes_the_footprint_and_its_holes_move(monkeypatch):
    from steward.assets.generators import steward_bot
    from steward.ego.estimator import EgoEstimator
    monkeypatch.setenv("STEWARD_SAM_BOARD_PRIOR_FIX", "1")
    est = EgoEstimator(robot_model=steward_bot().to_dict())
    true_c, yaw = np.array([-0.0478, -0.665]), 0.177
    t = _track(_cloud(true_c, yaw, np.random.default_rng(1)), (0.321, 0.294, 0.03), yaw + 1.5)
    est.tracks[t.id] = t
    est._board_prior_boxes()
    assert sorted(np.round(t.size[:2], 3).tolist()) == [0.2, 0.28]
    assert float(np.hypot(*(t.pos[:2] - true_c))) < 0.008
    assert abs(math.remainder(t.yaw - yaw, math.pi)) < math.radians(2.5)
    # every hole within 1 cm of the true one (modulo the board's half-turn symmetry)
    rot = lambda a: np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
    layout = np.array([(0.07, 0.05), (0.07, -0.05), (-0.07, 0.05), (-0.07, -0.05)])
    got, want = t.pos[:2] + layout @ rot(t.yaw).T, true_c + layout @ rot(yaw).T
    assert max(float(np.min(np.hypot(*(want - g).T))) for g in got) < 0.01


def test_a_board_on_its_footprint_a_small_part_or_a_named_other_part_is_left_alone(monkeypatch):
    from steward.assets.generators import steward_bot
    from steward.ego.estimator import EgoEstimator
    monkeypatch.setenv("STEWARD_SAM_BOARD_PRIOR_FIX", "1")
    est = EgoEstimator(robot_model=steward_bot().to_dict())
    pts = _cloud(np.array([-0.0478, -0.665]), 0.177, np.random.default_rng(2))
    on = _track(pts, (0.285, 0.205, 0.025), 0.2)
    est.tracks[on.id] = on
    other = _track(pts, (0.321, 0.294, 0.03), 0.2, label="pill_bottle")
    other.id = "e:9"
    est.tracks[other.id] = other
    before = [(t.pos.copy(), t.yaw, t.size.copy()) for t in (on, other)]
    est._board_prior_boxes()
    for t, (p, y, s) in zip((on, other), before):
        assert np.array_equal(t.pos, p) and t.yaw == y and np.array_equal(t.size, s)


def test_without_the_flag_update_never_reboxes(monkeypatch):
    import inspect
    from steward.ego.estimator import EgoEstimator
    monkeypatch.delenv("STEWARD_SAM_BOARD_PRIOR_FIX", raising=False)
    src = inspect.getsource(EgoEstimator)
    assert 'os.environ.get("STEWARD_SAM_BOARD_PRIOR_FIX") == "1":' in src
    assert 'self._board_prior_boxes()' in src


def test_a_prior_boxed_board_absorbs_its_sam_bosses_named_toy_screw(monkeypatch):
    from steward.assets.generators import steward_bot
    from steward.ego.estimator import EgoEstimator, Track
    monkeypatch.setenv("STEWARD_SAM_BOARD_PRIOR_FIX", "1")
    monkeypatch.setenv("STEWARD_BOSS_REGISTER_FIX", "1")
    est = EgoEstimator(robot_model=steward_bot().to_dict())
    true_c, yaw = np.array([-0.0478, -0.665]), 0.177
    board = _track(_cloud(true_c, yaw, np.random.default_rng(3)), (0.321, 0.294, 0.03), yaw + 1.5)
    est.tracks[board.id] = board
    rot = np.array([[math.cos(yaw), -math.sin(yaw)], [math.sin(yaw), math.cos(yaw)]])
    layout = [(0.07, 0.05), (0.07, -0.05), (-0.07, 0.05), (-0.07, -0.05)]
    for k, h in enumerate(layout):
        xy = true_c + rot @ np.array(h)
        t = Track(id=f"e:{30 + k}", category_counts={"toy_screw": 5.0}, pos=np.array([xy[0], xy[1], 0.785]),
                  var=np.full(3, 1e-5), yaw=0.0, yaw_var=1e-4, size=np.array([0.056, 0.053, 0.032]),
                  observations=15, first_seen=0.0, last_seen=0.0, existence=1.0, label="toy_screw" if k else None)
        est.tracks[t.id] = t
    screw = Track(id="e:8", category_counts={"toy_screw": 5.0}, pos=np.array([0.32, -0.8, 0.786]), var=np.full(3, 1e-5),
                  yaw=0.0, yaw_var=1e-4, size=np.array([0.055, 0.052, 0.07]), observations=40, first_seen=0.0,
                  last_seen=0.0, existence=1.0)
    est.tracks[screw.id] = screw
    est._board_prior_boxes()
    est._register_board_bosses()
    assert sorted(est.tracks) == ["e:6", "e:8"]
    assert float(np.hypot(*(board.pos[:2] - true_c))) < 0.004


def test_a_screw_merged_into_the_board_cloud_does_not_pull_the_fit(monkeypatch):
    from steward.assets.generators import steward_bot
    from steward.ego.estimator import EgoEstimator
    monkeypatch.setenv("STEWARD_SAM_BOARD_PRIOR_FIX", "1")
    est = EgoEstimator(robot_model=steward_bot().to_dict())
    true_c, yaw = np.array([-0.0478, -0.665]), 0.177
    pts = _cloud(true_c, yaw, np.random.default_rng(4))
    # A standing screw at the board edge raises the box height to 12 cm.
    g = np.stack(np.meshgrid(np.arange(-0.025, 0.025, 0.005), np.arange(-0.025, 0.025, 0.005),
                             np.arange(0.77, 0.87, 0.006)), -1).reshape(-1, 3)
    g[:, :2] += true_c + np.array([0.19, 0.06])
    t = _track(np.vstack([pts, g]), (0.314, 0.278, 0.12), yaw + 1.4)
    est.tracks[t.id] = t
    est._board_prior_boxes()
    rot = lambda a: np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
    layout = np.array([(0.07, 0.05), (0.07, -0.05), (-0.07, 0.05), (-0.07, -0.05)])
    got, want = t.pos[:2] + layout @ rot(t.yaw).T, true_c + layout @ rot(yaw).T
    assert max(float(np.min(np.hypot(*(want - g).T))) for g in got) < 0.01


def test_a_standing_screw_with_a_long_flat_sam_box_is_held_upright():
    from steward.ego.estimator import Track, _standing_screw_feature
    from steward.ego.fasten_geometry import nominal_tool
    # The SAM box of the standing 66 mm screw extends onto the board.
    t = Track(id="e:526", category_counts={"toy_screw": 5.0}, pos=np.array([0.32, -0.75, 0.786]), var=np.full(3, 1e-5),
              yaw=0.0, yaw_var=1e-4, size=np.array([0.126, 0.043, 0.07]), observations=20, first_seen=0.0,
              last_seen=0.0, existence=1.0)
    flat = nominal_tool("toy_screw", t.pos, t.size, np.eye(3), 1.0)
    assert abs(flat["axis"][2]) < 0.1
    up = _standing_screw_feature(t, flat, 1.0)
    assert up["axis"] == [0.0, 0.0, 1.0] and abs(up["lengthM"] - 0.07) < 1e-9
    assert abs(up["head"][2] - up["tip"][2] - 0.07) < 1e-9
    # Lying (tip seen on its side) or short: left as it was.
    t.tip_roll, t.tip_roll_source = math.pi / 2, "observed"
    assert _standing_screw_feature(t, flat, 1.0) is flat
    t.tip_roll, t.size = 0.0, np.array([0.07, 0.045, 0.045])
    assert _standing_screw_feature(t, flat, 1.0) is flat


def test_a_held_screw_never_takes_or_blocks_a_board_sized_region(monkeypatch):
    from steward.ego.estimator import Track, _held_screw_region_too_big
    screw = Track(id="e:9", category_counts={"toy_screw": 5.0}, pos=np.array([-0.1, -0.72, 0.87]), var=np.full(3, 1e-5),
                  yaw=0.0, yaw_var=1e-4, size=np.array([0.016, 0.016, 0.07]), observations=20, first_seen=0.0,
                  last_seen=0.0, existence=1.0)
    monkeypatch.delenv("STEWARD_SAM_BOARD_PRIOR_FIX", raising=False)
    assert not _held_screw_region_too_big(screw, 0.28)
    monkeypatch.setenv("STEWARD_SAM_BOARD_PRIOR_FIX", "1")
    assert _held_screw_region_too_big(screw, 0.28)
    assert not _held_screw_region_too_big(screw, 0.12)
    driver = Track(id="e:10", category_counts={"electric_screwdriver": 5.0}, pos=np.array([0.0, 0.0, 0.8]),
                   var=np.full(3, 1e-5), yaw=0.0, yaw_var=1e-4, size=np.array([0.17, 0.05, 0.04]), observations=20,
                   first_seen=0.0, last_seen=0.0, existence=1.0)
    assert not _held_screw_region_too_big(driver, 0.28)


def test_a_cut_board_box_is_refitted(monkeypatch):
    from steward.assets.generators import steward_bot
    from steward.ego.estimator import EgoEstimator
    monkeypatch.setenv("STEWARD_SAM_BOARD_PRIOR_FIX", "1")
    est = EgoEstimator(robot_model=steward_bot().to_dict())
    true_c, yaw = np.array([-0.0478, -0.665]), 0.177
    board = _track(_cloud(true_c, yaw, np.random.default_rng(5)), (0.223, 0.204, 0.07), yaw)
    est.tracks[board.id] = board
    est._board_prior_boxes()
    assert sorted(float(v) for v in board.size[:2]) == [0.2, 0.28]


def test_a_screw_dropped_during_the_approach_is_the_load_not_the_driver_beside_it(monkeypatch):
    from steward.assets.generators import steward_bot
    from steward.ego.estimator import EgoEstimator, Track
    for flag in ("1", None):
        if flag:
            monkeypatch.setenv("STEWARD_SAM_BOARD_PRIOR_FIX", flag)
        else:
            monkeypatch.delenv("STEWARD_SAM_BOARD_PRIOR_FIX", raising=False)
        est = EgoEstimator(robot_model=steward_bot().to_dict())
        grip = est.gripper_position()
        screw = Track(id="e:224", category_counts={"toy_screw": 5.0}, pos=grip + np.array([0.0, 0.0, -0.01]),
                      var=np.full(3, 1e-4), yaw=0.0, yaw_var=1e-2, size=np.array([0.08, 0.055, 0.07]),
                      observations=9, first_seen=0.0, last_seen=0.0, existence=1.0, label="toy_screw")
        driver = Track(id="e:74", category_counts={"electric_screwdriver": 5.0}, pos=grip + np.array([0.0, 0.06, -0.02]),
                       var=np.full(3, 1e-4), yaw=0.0, yaw_var=1e-2, size=np.array([0.17, 0.06, 0.04]),
                       observations=30, first_seen=0.0, last_seen=0.0, existence=1.0, label="electric_screwdriver")
        est.tracks = {screw.id: screw, driver.id: driver}
        est._drop(screw, "seen through")
        held = est.mark_held("e:224", at=grip.tolist())
        if flag:
            assert held == "e:224" and est.tracks["e:224"].category == "toy_screw"
            assert float(np.linalg.norm(est.tracks["e:224"].held_offset)) < 0.02
        else:
            assert held == "e:74"
