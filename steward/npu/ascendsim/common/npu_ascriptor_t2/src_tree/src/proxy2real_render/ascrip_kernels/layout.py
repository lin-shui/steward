"""Shared camera parameters and stage buffer layout constants."""

from dataclasses import dataclass

BATCH_MAX_VIEWS = 3

CHUNK_SIZE = 64
CULL_GROUP = 256
PROJECT_GROUP_CHUNKS = 16
PROJECT_GROUP_CAPACITY = 2 * CHUNK_SIZE * PROJECT_GROUP_CHUNKS

ENTRY_BLOCK = 256
TILE_SIZE = 8
TILE_COLUMNS = 32

ROW_INDEX_CAPACITY = 2 * ENTRY_BLOCK
ROW_INDEX_COUNT_BITS = ENTRY_BLOCK.bit_length()
ROW_INDEX_COUNT_MASK = (1 << ROW_INDEX_COUNT_BITS) - 1

NO_TRIANGLE = 2**31 - 1
INFINITE_DEPTH_BITS = 0x7F800000

SHADE_BLOCK = 64
SHADE_FIELDS = 10
SHADE_META = 5  # The final row is reserved in the device buffer.
SHADE_RAYS = 3

LOD_FIELDS = 7
LOD_META = 9

SAPIEN2, SAPIEN3 = 2, 3
SAPIEN_MATERIAL_FIELDS = 13


@dataclass(frozen=True, slots=True)
class Camera:
    intrinsics: tuple[float, float, float, float]
    width: int
    height: int
    near: float
    cull: float = 0.0
