"""Supply the phase1 camera channel in the native MetaWorld adapter process."""

from __future__ import annotations

import io
import json
from pathlib import Path
import sys

import numpy as np


def anonymous_mask(segmentation, geom_bodies, geom_type, rng):
    """Group visible geometry by body and give it fresh nonsemantic IDs in each frame."""
    visible = segmentation[..., 1] == geom_type
    bodies = geom_bodies[segmentation[..., 0][visible]]
    values, indices, counts = np.unique(bodies, return_inverse=True, return_counts=True)
    ids = np.zeros(len(values), dtype=np.uint8)
    largest = counts.argsort()[::-1][:255]
    ids[largest] = rng.permutation(np.arange(1, 256))[:len(largest)]
    mask = np.zeros(visible.shape, dtype=np.uint8)
    mask[visible] = ids[indices]
    return mask


def main():
    """Add masks to the downloaded port without editing cached files or changing its evaluator."""
    bridge = Path(sys.argv.pop(1)).resolve()
    if bridge.name != "planar_bridge.py" or sys.argv.pop(1) != "metaworld_port":
        raise ValueError("expected the MetaWorld planar bridge")
    sys.path.insert(0, str(bridge.parent))
    import metaworld_port as mw
    import mujoco
    import planar_bridge

    planar_bridge.install_wrappers(mw, mw.lb)

    class PhaseOnePort(mw.MetaWorldPort):
        def camera_png(self, cam, width=None, height=None):
            from PIL import Image

            if cam in self.cameras or not cam:
                return super().camera_png(cam, width, height)
            if cam in ("mask-corner", "mask-gripperPOV"):
                with np.load(io.BytesIO(self.rgbd(cam.removeprefix("mask-")))) as frame:
                    mask = frame["mask"].astype(np.uint32)
                    colors = np.stack([(mask * k) % 256 for k in (67, 139, 203)], axis=-1)
                    image = np.where(mask[..., None], frame["rgb"] * .42 + colors * .58, frame["rgb"])
            else:
                # Both displays use the fixed Sawyer base as the origin.
                camera = mujoco.MjvCamera()
                camera.type = mujoco.mjtCamera.mjCAMERA_FREE
                origin, axes = self._root()
                camera.lookat[:] = origin + axes @ np.array([0, .67, .12])
                camera.distance = 1.24
                camera.azimuth = {"south": 270, "southeast": 225, "southwest": 315, "top": 90}[cam]
                camera.elevation = -89.9 if cam == "top" else -32
                opt = mujoco.MjvOption()
                opt.sitegroup[:] = 0
                key = (480, 360)
                if key not in self._gl:
                    self._gl[key] = mujoco.Renderer(self.m, key[1], key[0])
                renderer = self._gl[key]
                renderer.update_scene(self.d, camera=camera, scene_option=opt)
                image = renderer.render()
            buf = io.BytesIO()
            Image.fromarray(image.astype(np.uint8)).save(buf, format="PNG")
            return buf.getvalue()

        def sensors(self):
            return dict(super().sensors(), masks=True)

        def rgbd(self, cam):
            cam = cam or mw.CAMERAS[0]
            rgb, metres = self.image(cam)
            renderer = self._gl[self.cameras[cam]]
            renderer.enable_segmentation_rendering()
            try:
                # Reuse the depth scene, including its hidden goal and end-effector sites.
                segmentation = renderer.render()
            finally:
                renderer.disable_segmentation_rendering()
            if cam in self.upright:
                segmentation = segmentation[::-1, ::-1]
            mask = anonymous_mask(segmentation, self.m.geom_bodyid, mujoco.mjtObj.mjOBJ_GEOM,
                                  np.random.default_rng())
            mm = np.rint(metres * 1000)
            header = self.sensors()
            header.pop("imaging", None)
            buf = io.BytesIO()
            np.savez_compressed(buf, camera=np.array(cam), rgb=rgb, mask=mask,
                                depth=np.where((mm > 0) & (mm <= 65535), mm, 0).astype(np.uint16),
                                fovy=np.float32(self.camera_fovy(cam)), header=np.array(json.dumps(header)))
            return buf.getvalue()

    mw.MetaWorldPort = PhaseOnePort
    mw.main()


if __name__ == "__main__":
    main()
