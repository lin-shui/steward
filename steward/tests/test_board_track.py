"""Keep distinct tracks for a board and the hardware resting on it."""

from __future__ import annotations

import numpy as np


def _board_and_screw(board_label: str | None = "screw_board",
                     board_counts: dict | None = None):
    from steward.assets.generators import steward_bot
    from steward.ego.estimator import EgoEstimator, Track

    est = EgoEstimator(robot_model=steward_bot().to_dict())
    # The screw-board phase1 numbers: board e:3 (301 views) at its centre, the released screw e:167 in hole_2 ~6 cm off.
    est.tracks["e:3"] = Track(id="e:3", category_counts=board_counts or {"screw_board": 150.0, "plate": 120.0},
                              pos=np.array([-0.05, -0.657, 0.767]), var=np.full(3, 1e-5), yaw=0.0, yaw_var=1e-4,
                              size=np.array([0.267, 0.185, 0.019]), observations=301, first_seen=0.0,
                              last_seen=0.0, existence=1.0, label=board_label)
    est.tracks["e:167"] = Track(id="e:167", category_counts={"toy_screw": 40.0}, pos=np.array([-0.09, -0.61, 0.79]),
                                var=np.full(3, 1e-5), yaw=0.0, yaw_var=1e-4, size=np.array([0.02, 0.02, 0.066]),
                                observations=40, first_seen=0.0, last_seen=0.0, existence=1.0, label="toy_screw")
    est._merge_same_place(np.array([-0.12, -1.43, 1.2]))
    return est


def test_the_board_and_the_screw_stay_two_tracks():
    est = _board_and_screw()
    assert {"e:3", "e:167"} <= set(est.tracks)
    assert est.tracks["e:3"].category == "screw_board"


def test_an_unnamed_plate_read_of_the_board_is_kept_apart_too():
    est = _board_and_screw(board_label=None, board_counts={"plate": 5.0, "screw_board": 4.0})
    assert {"e:3", "e:167"} <= set(est.tracks)


def test_a_named_tool_on_the_board_does_not_merge_into_it_as_one_surface():
    from steward.assets.generators import steward_bot
    from steward.ego.estimator import EgoEstimator, Track, _voxelize

    est = EgoEstimator(robot_model=steward_bot().to_dict())
    # The parked driver e:5306 (83 views) on the board e:9 (3127 views).
    xs, ys = np.meshgrid(np.linspace(-0.19, 0.09, 29), np.linspace(-0.75, -0.55, 21))
    board = np.c_[xs.ravel(), ys.ravel(), np.full(xs.size, 0.775)]
    driver = board[(board[:, 0] > -0.05) & (board[:, 0] < 0.09) & (np.abs(board[:, 1] + 0.62) < 0.03)]
    driver = np.vstack([driver, driver + [0.0, 0.0, 0.02]])  # half its voxels on the board plane
    for tid, label, pts, n in (("e:9", "screw_board", board, 3127), ("e:5306", "electric_screwdriver", driver, 83)):
        lo, hi = pts.min(0), pts.max(0)
        est.tracks[tid] = Track(id=tid, category_counts={label: float(n)}, pos=(lo + hi) / 2, var=np.full(3, 1e-5),
                                yaw=0.0, yaw_var=1e-4, size=hi - lo + 0.01, observations=n, first_seen=0.0,
                                last_seen=0.0, existence=1.0, label=label, voxels=_voxelize(pts))
    est._merge_same_surface(np.array([0.97, -0.69, 1.2]))
    assert {"e:9", "e:5306"} <= set(est.tracks)


def test_a_strip_beside_the_board_does_not_swell_it_as_one_surface():
    from steward.assets.generators import steward_bot
    from steward.ego.estimator import EgoEstimator, Track, _voxelize

    est = EgoEstimator(robot_model=steward_bot().to_dict())
    # A one-view "bowl" strip (0.25 x 0.04) half on the board e:5337 (1034 views).
    xs, ys = np.meshgrid(np.linspace(-0.18, 0.10, 29), np.linspace(-0.75, -0.55, 21))
    board = np.c_[xs.ravel(), ys.ravel(), np.full(xs.size, 0.775)]
    sx, sy = np.meshgrid(np.linspace(-0.05, 0.20, 26), np.linspace(-0.62, -0.59, 4))
    strip = np.c_[sx.ravel(), sy.ravel(), np.full(sx.size, 0.775)]
    for tid, cat, pts, n, label in (("e:5337", "screw_board", board, 1034, "screw_board"),
                                    ("e:7868", "bowl", strip, 1, None)):
        lo, hi = pts.min(0), pts.max(0)
        est.tracks[tid] = Track(id=tid, category_counts={cat: float(n)}, pos=(lo + hi) / 2, var=np.full(3, 1e-5),
                                yaw=0.0, yaw_var=1e-4, size=hi - lo + 0.01, observations=n, first_seen=0.0,
                                last_seen=0.0, existence=1.0, label=label, voxels=_voxelize(pts))
    est._merge_same_surface(np.array([1.27, -1.0, 1.2]))
    assert max(est.tracks["e:5337"].size[:2]) < 0.32


def test_the_board_is_not_a_second_name_for_the_driver_parked_on_it():
    from steward.assets.generators import steward_bot
    from steward.ego.estimator import EgoEstimator, Track

    est = EgoEstimator(robot_model=steward_bot().to_dict())
    # Board e:20 (2506 views, labelled) and the driver read as car_body 6 cm off its centre.
    est.tracks["e:20"] = Track(id="e:20", category_counts={"screw_board": 50.0, "plate": 40.0},
                               pos=np.array([-0.049, -0.642, 0.765]), var=np.full(3, 1e-5), yaw=0.0, yaw_var=1e-4,
                               size=np.array([0.267, 0.19, 0.021]), observations=2506, first_seen=0.0,
                               last_seen=0.0, existence=1.0, label="screw_board")
    est.tracks["e:3652"] = Track(id="e:3652", category_counts={"car_body": 10.0}, pos=np.array([0.01, -0.655, 0.8]),
                                 var=np.full(3, 1e-5), yaw=0.0, yaw_var=1e-4, size=np.array([0.155, 0.055, 0.09]),
                                 observations=40, first_seen=0.0, last_seen=0.0, existence=1.0)
    est._merge_same_place(np.array([0.18, 0.17, 1.2]))
    assert "e:20" in est.tracks


def test_the_board_keeps_its_id_over_a_mask_of_the_board_and_its_screws():
    from steward.assets.generators import steward_bot
    from steward.ego.estimator import EgoEstimator, Track

    est = EgoEstimator(robot_model=steward_bot().to_dict())
    # Board e:15 (922 views, labelled) and a "bowl" mask over it and its screws.
    est.tracks["e:15"] = Track(id="e:15", category_counts={"screw_board": 50.0}, pos=np.array([-0.049, -0.656, 0.767]),
                               var=np.full(3, 1e-5), yaw=0.0, yaw_var=1e-4, size=np.array([0.279, 0.202, 0.019]),
                               observations=922, first_seen=0.0, last_seen=0.0, existence=1.0, label="screw_board")
    est.tracks["e:2571"] = Track(id="e:2571", category_counts={"bowl": 3.0}, pos=np.array([-0.052, -0.653, 0.8]),
                                 var=np.full(3, 1e-5), yaw=0.0, yaw_var=1e-4, size=np.array([0.293, 0.214, 0.09]),
                                 observations=3, first_seen=0.0, last_seen=0.0, existence=1.0)
    est._merge_same_place(np.array([0.02, -1.43, 1.2]))
    assert set(est.tracks) == {"e:15"}
