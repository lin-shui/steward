"""Camera-only recovery of a shuffled print, including its tile rotations."""

import math

import numpy as np
import pytest

from steward.ego.print_grid import read_grid
from steward.math3d import quat_from_matrix


def test_reference_survives_a_view_change_and_each_tile_has_a_unique_visual_match():
    side, width = 3, 0.12
    h, w = 320, 640
    pose = {"p": [0, 0, 0.5], "q": quat_from_matrix(np.array([[0, -1, 0], [0, 0, 1], [-1, 0, 0]]))}
    fovy = math.degrees(2 * math.atan(h / 1000))
    colors = np.random.default_rng(45).integers(0, 256, (side, side, 8, 8, 3), dtype=np.uint8)
    patches = colors.repeat(5, 2).repeat(5, 3)
    reference = patches.transpose(0, 2, 1, 3, 4).reshape(120, 120, 3)
    rgb = np.zeros((h, w, 3), dtype=np.uint8)
    mask = np.zeros((h, w), dtype=np.uint16)
    frame = {"depth": np.full((h, w), 0.5), "fovy": fovy, "rgb": rgb, "mask": mask}
    mask[30:166, 40:176] = 59
    rgb[38:158, 48:168] = reference
    first, stored = read_grid([(frame, pose)], None, side, width)
    assert first["status"] == "need_tiles"
    rgb.fill(0)
    mask.fill(0)
    turns = [1, 3, 2, 0, 2, 3, 0, 1, 2]
    for i, cell in enumerate([7, 3, 4, 1, 8, 5, 0, 6, 2]):
        r, c = divmod(cell, side)
        x, y = 190 + 52 * (i % 3), 45 + 52 * (i // 3)
        rgb[y : y + 40, x : x + 40] = np.rot90(patches[r, c], turns[cell])
        mask[y : y + 40, x : x + 40] = i + 71
    unseen, _ = read_grid([(frame, pose)], None, side, width)
    assert unseen["status"] == "need_reference"
    observed, _ = read_grid([(frame, pose)], stored, side, width)
    assert observed["visibleTiles"] == 9
    for cell, tile in enumerate(observed["tiles"]):
        assert (tile["row"], tile["col"]) == divmod(cell, side)
        assert (tile["turnDeg"] + 90 * turns[cell] + 180) % 360 - 180 == pytest.approx(0, abs=1)
        assert tile["score"] > 0.75 and tile["margin"] > 0.2
    # A uniform cardboard face has a measurable position but no printed cell or heading.
    rgb[45:85, 190:230] = [123, 96, 72]
    mixed, _ = read_grid([(frame, pose)], stored, side, width)
    assert mixed["visibleTiles"] == 9
    assert len(mixed["tiles"]) == 8
    assert [face["interiorColors"] for face in mixed["plainFaces"]] == [1]
    assert (2, 1) not in {(tile["row"], tile["col"]) for tile in mixed["tiles"]}
    with pytest.raises(ValueError, match="width"):
        read_grid([], stored, side, float("nan"))
