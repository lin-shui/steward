"""A long smear does not swallow the sideboard."""
import numpy as np

from steward.assets.generators import steward_bot
from steward.ego.estimator import EgoEstimator, Track, _voxelize


def _track(oid, category, pos, size, observations):
    return Track(id=oid, category_counts={category: 5.0}, pos=np.array(pos), var=np.full(3, 1e-4), yaw=0.0,
                 yaw_var=1e-3, size=np.array(size), observations=observations, first_seen=0.0, last_seen=0.0,
                 existence=1.0)


def _block(origin, size, step=0.08):
    xs = np.arange(origin[0], origin[0] + size[0], step)
    ys = np.arange(origin[1], origin[1] + size[1], step)
    zs = np.arange(origin[2], origin[2] + size[2], step)
    return np.array([[x, y, z] for x in xs for y in ys for z in zs])


def test_a_room_long_unknown_box_does_not_absorb_the_sideboard():
    est = EgoEstimator(robot_model=steward_bot().to_dict())
    board = _track("e:20", "sideboard", [-2.76, 0.6, 0.42], [0.5, 1.4, 0.84], 30)
    smear = _track("e:21", "unknown", [0.0, 0.0, 0.42], [5.0, 0.5, 0.84], 60)
    board.voxels = _voxelize(_block([-3.0, -0.1, 0.02], [0.48, 1.4, 0.8]))
    smear.voxels = _voxelize(_block([-2.5, -0.25, 0.02], [5.0, 0.48, 0.8]))
    est.tracks = {"e:20": board, "e:21": smear}
    est._join_abutting_furniture(np.array([0.0, -1.5, 1.2]))
    assert set(est.tracks) == {"e:20", "e:21"}
