# Runtime compatibility for a source-built aarch64 SAPIEN 2.2.2, which has no sapien.sensor (stereo depth sensor).
# ManiSkill2_real2sim imports it at module top in sensors/depth_camera.py; the Google Robot does not use that camera.
# This registers a placeholder module so the import succeeds; the benchmark sources stay unchanged.
import sys
import types

if "sapien.sensor" not in sys.modules:
    _m = types.ModuleType("sapien.sensor")

    class _Unavailable:
        def __init__(self, *args, **kwargs):
            raise ImportError("sapien.sensor is not part of this SAPIEN build")

    _m.StereoDepthSensor = _m.StereoDepthSensorConfig = _Unavailable
    sys.modules["sapien.sensor"] = _m
