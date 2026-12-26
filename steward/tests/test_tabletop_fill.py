"""Opt-in, STEWARD_TABLETOP_FILL_FIX=1: objects on a table that fills most of the
view are still clustered."""

from __future__ import annotations

import numpy as np

from steward.ego.providers.geometric_masks import _elevation_ref


def test_the_elevation_reference_drops_toward_a_lower_plane(monkeypatch):
    up = np.array([0.0, 0.0, 1.0])
    planes = [(up, np.array([0.0, 0.0, -0.75]), None), (up, np.array([0.0, 0.0, -1.5]), None)]
    monkeypatch.setenv("STEWARD_TABLETOP_FILL_FIX", "1")
    # The 35th percentile sat at -0.761 m, the table plane at -0.75 m.
    assert _elevation_ref(-0.761, planes, up) == -1.25
    assert -0.75 > _elevation_ref(-0.761, planes, up) + 0.08
    assert _elevation_ref(-0.761, planes[:1], up) == -0.761
    monkeypatch.delenv("STEWARD_TABLETOP_FILL_FIX")
    assert _elevation_ref(-0.761, planes, up) == -0.761
