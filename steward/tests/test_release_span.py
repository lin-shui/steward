"""A release clears the observation span from the pick location."""

from __future__ import annotations

import numpy as np


def _released():
    from steward.assets.generators import steward_bot
    from steward.ego.estimator import EgoEstimator, Track, _small_observations_apart

    est = EgoEstimator(robot_model=steward_bot().to_dict())
    # Screw e:10 held over hole_2, its span still the box at its pick spot.
    est.tracks["e:10"] = Track(id="e:10", category_counts={"toy_screw": 40.0}, pos=np.array([-0.1075, -0.6009, 0.8047]),
                               var=np.full(3, 1e-4), yaw=0.0, yaw_var=1e-4, size=np.array([0.043, 0.037, 0.063]),
                               observations=261, first_seen=0.0, last_seen=0.0, existence=1.0, label="toy_screw",
                               held=True, span=np.array([[0.3161, -0.6964, 0.7757], [0.3804, -0.6339, 0.8186]]))
    est.held_id = "e:10"
    assert est.release_at("e:10", [-0.1168, -0.6021])
    seen_at_spot = np.array([[-0.131, -0.633, 0.786], [-0.090, -0.592, 0.840]])  # its view at the hole, t=31.8
    return est.tracks["e:10"], _small_observations_apart(est.tracks["e:10"].span, seen_at_spot)


def test_the_released_screw_forgets_the_span_of_its_pick_spot():
    track, apart = _released()
    assert track.span is None and not apart
