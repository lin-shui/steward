"""Object-id codes shared by the simulation side and the NPU worker (NumPy only)."""

import numpy as np

OBJ_GEOM = 5  # mujoco.mjtObj.mjOBJ_GEOM
OBJ_SITE = 6  # mujoco.mjtObj.mjOBJ_SITE


def segmentation_from_code(code):
    """Worker id code (geom g -> g, site s -> -2 - s, background -1) to MuJoCo (objid, objtype) int32."""
    code = np.asarray(code, np.int32)
    out = np.empty(code.shape + (2,), np.int32)
    np.copyto(out[..., 0], np.where(code >= -1, code, -2 - code))
    np.copyto(out[..., 1], np.where(code >= 0, OBJ_GEOM, np.where(code == -1, -1, OBJ_SITE)))
    return out


def code_from_triangle_geom(tri_geom):
    """Per-triangle id code from the pack's ``tri_geom`` (geom g, or -1 - s for site s)."""
    tri_geom = np.asarray(tri_geom, np.int64)
    return np.where(tri_geom >= 0, tri_geom, tri_geom - 1).astype(np.int32)


def segmentation_tables(tri_geom):
    """Per-triangle MuJoCo (objid, objtype), int32 (T + 1, 2); the last row (-1, -1) is the background."""
    seg = segmentation_from_code(code_from_triangle_geom(tri_geom))
    return np.concatenate([seg, np.full((1, 2), -1, np.int32)])
