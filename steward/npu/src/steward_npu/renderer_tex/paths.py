"""Locations of the T2 renderer and scene-export code used by this backend.

The T2 renderer and scene-export code is in ``steward/npu/ascendsim``;
``STEWARD_ASCENDSIM_DIR`` overrides that location. Subpaths used:

- ``common/npu_ascriptor_t2/src_tree/src`` (Python package ``proxy2real_render``, NPU side only)
- ``libero/torch_gpu/fast_tex/{mj_dump,mjx_dump,mujoco_export}.py`` (MuJoCo scene export, CPU side)

The compiled Ascend C operator package is built from the first path with
``common/npu_ascriptor_t2/compile.sh`` into
``common/npu_ascriptor_t2/build/custom_op/vendors/customize``; set ``STEWARD_NPU_TEX_VENDOR``
only for a package built elsewhere.
"""

import os
from pathlib import Path

EXPORTER_SUBPATH = Path("libero/torch_gpu/fast_tex")
T2_SUBPATH = Path("common/npu_ascriptor_t2")
EXPORTER_FILES = ("mj_dump.py", "mjx_dump.py", "mujoco_export.py")


def ascendsim_dir() -> Path:
    env = os.environ.get("STEWARD_ASCENDSIM_DIR")
    if env:
        return Path(env)
    # src/steward_npu/renderer_tex/paths.py -> steward/npu/ascendsim
    return Path(__file__).resolve().parents[3] / "ascendsim"


def exporter_dir() -> Path:
    return ascendsim_dir() / EXPORTER_SUBPATH


def t2_source_dir() -> Path:
    return ascendsim_dir() / T2_SUBPATH / "src_tree" / "src"


def vendor_dir() -> Path:
    env = os.environ.get("STEWARD_NPU_TEX_VENDOR")
    if env:
        return Path(env)
    return ascendsim_dir() / T2_SUBPATH / "build" / "custom_op" / "vendors" / "customize"


def cache_dir() -> Path:
    env = os.environ.get("STEWARD_NPU_TEX_CACHE")
    if env:
        return Path(env)
    import tempfile

    return Path(tempfile.gettempdir()) / f"steward_npu_tex_cache_{os.getuid()}"
