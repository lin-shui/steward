"""Optional NPU backend: AscendSim Ascriptor T2 white-model-texture renderer for live MuJoCo scenes.

Importing this package does not change ``mujoco.Renderer``; call :func:`install` (or start
with ``python -m steward_npu.renderer_tex``) with ``STEWARD_RENDER_BACKEND=npu_tex``.
The output is unlit textured clay (flat material colour or texture times a fixed
directional clay factor), not MuJoCo's lit image; depth and segmentation follow MuJoCo.
"""
