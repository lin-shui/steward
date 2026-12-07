"""Render T2 camera batches with the ACLNN device chain."""

from dataclasses import dataclass
import os

import numpy as np
import torch
import torch_npu  # Register the Ascend device with PyTorch.

from .loaders.calvin import Episode as CalvinEpisode
from .loaders.mujoco_materials import prepare_scene
from .loaders.robotwin import Episode as RoboTwinEpisode
from .loaders.sapien import Episode as SapienEpisode
from .scene import Frame
from .ascrip_kernels.layout import BATCH_MAX_VIEWS
from .custom_op.aclnn import _StreamWorkspace
from .custom_op.batch import DeviceBatchFrame


@dataclass(frozen=True, slots=True)
class _BatchInputs:
    cameras: tuple[str, ...]
    width: int
    height: int
    poses: torch.Tensor
    world_from_camera: torch.Tensor
    intrinsics: torch.Tensor
    rays: torch.Tensor
    cull_exempt_views: int
    camera_offsets: torch.Tensor | None
    far_planes: torch.Tensor | None
    entity_rgb: torch.Tensor | None


@dataclass(frozen=True, slots=True)
class DeviceImage:
    camera: str
    rgb: torch.Tensor
    triangle_raw: torch.Tensor
    depth_raw_bits: torch.Tensor

    def to_host(self) -> dict[str, np.ndarray]:
        bits = self.depth_raw_bits.cpu().numpy()
        return {
            "rgb": self.rgb.cpu().numpy(),
            "triangle_raw": self.triangle_raw.cpu().numpy(),
            "depth_raw_bits": bits,
            "depth_native": bits.astype(np.int32).view(np.float32),
        }


class Renderer:
    def __init__(self, episode, vendor):
        self.cann_path = os.environ.get("ASCEND_HOME_PATH") or os.environ.get("ASCEND_TOOLKIT_HOME")
        if not self.cann_path:
            raise ValueError("Source the CANN environment before rendering")
        torch.set_num_threads(1)
        torch.npu.set_device(0)
        torch.npu.set_per_process_memory_fraction(8 / 64, 0)
        self.device = torch.device("npu:0")
        self.vendor = vendor
        if isinstance(episode, SapienEpisode):
            from .loaders.sapien_materials import prepare_scene as prepare_sapien_scene

            self.scene, self.near = prepare_sapien_scene(episode, self.device)
            light_dtype = np.float32
        elif isinstance(episode, RoboTwinEpisode):
            from .loaders.robotwin_materials import prepare_scene as prepare_robotwin_scene

            self.scene, self.near = prepare_robotwin_scene(episode, self.device)
            light_dtype = np.float32
        elif isinstance(episode, CalvinEpisode):
            from .loaders.calvin_materials import prepare_scene as prepare_calvin_scene

            self.scene, self.near = prepare_calvin_scene(episode, self.device)
            light_dtype = np.float32
        else:
            self.scene, self.near = prepare_scene(episode, self.device)
            light_dtype = np.float64
        light = np.array([-0.3, -0.6, -0.74], dtype=light_dtype)
        light /= np.linalg.norm(light)
        if isinstance(episode, RoboTwinEpisode):
            lighting = [*light, self.scene["inv_gamma"], self.scene["lod_bias"], 0, 0, 0]
        else:
            lighting = [*light, 0, *light, 0]
        self.light = torch.tensor(lighting, device=self.device, dtype=torch.float32)
        self.slot_capacity = 1 << 17
        self.entry_capacity = 1 << 17
        self.packet_capacity = 1 << 15
        self._calibrations = {}
        self._far_planes = {}
        self._workspaces = {}

    @staticmethod
    def synchronize():
        torch.npu.synchronize()

    def _calibrate(self, width, height, parameters):
        key = width, height, parameters
        if key not in self._calibrations:
            cameras = torch.tensor([(*values, width, height) for values in parameters],
                                   dtype=torch.float32, device=self.device)
            x = torch.arange(width + 1, dtype=torch.float32, device=self.device) + 0.5
            y = torch.arange(height + 1, dtype=torch.float32, device=self.device) + 0.5
            # Keep the camera ray arithmetic in the device's FP32 division mode.
            rx = (x - cameras[:, 2:3]) / cameras[:, 0:1]
            ry = (y - cameras[:, 3:4]) / cameras[:, 1:2]
            self._calibrations[key] = cameras, torch.cat((rx, ry), dim=1)
        return self._calibrations[key]

    def prepare_views(self, frame: Frame) -> _BatchInputs:
        views = frame.views
        if not 1 <= len(views) <= BATCH_MAX_VIEWS:
            raise ValueError("Choose one to three cameras per batch")
        width, height = views[0].width, views[0].height
        if not (0 < width < 32768 and 0 < height < 32768) or any(
            (view.width, view.height) != (width, height) for view in views
        ):
            raise ValueError("Batch requires equal camera sizes with sides below 32768")
        parameters = tuple((*view.intrinsics, self.near if view.near is None else view.near, view.cull)
                           for view in views)
        cameras, rays = self._calibrate(width, height, parameters)
        poses = torch.tensor(frame.poses, device=self.device, dtype=torch.float32).reshape(-1, 16)
        matrices = np.stack([view.world_from_camera for view in views])
        world_from_camera = torch.tensor(matrices, device=self.device, dtype=torch.float32).reshape(-1, 16)
        cull_exempt_views = sum(1 << i for i, view in enumerate(views) if view.cull_exempt)
        camera_offsets = None
        if "rgb_downsample" in self.scene:
            # RTfast rounds t @ R to FP32 before subtracting it from the camera-space dot product.
            translation = matrices[:, :3, 3]
            rotation = matrices[:, :3, :3]
            offsets = np.zeros((len(views), 1, 8), dtype=np.float32)
            offsets[:, 0, :3] = np.einsum("vi,vij->vj", translation, rotation)
            camera_offsets = torch.tensor(offsets, device=self.device)
        far_planes = entity_rgb = None
        if frame.entity_rgb is not None:
            key = tuple(view.far for view in views)
            if any(far is None for far in key):
                raise ValueError("CALVIN requires a far plane for each camera")
            if key not in self._far_planes:
                self._far_planes[key] = torch.tensor([(far, *([0.0] * 7)) for far in key],
                                                      device=self.device, dtype=torch.float32)
            far_planes = self._far_planes[key]
            entity_rgb = torch.tensor(frame.entity_rgb, device=self.device, dtype=torch.float32)
        return _BatchInputs(
            tuple(view.name for view in views), width, height, poses, world_from_camera, cameras, rays,
            cull_exempt_views, camera_offsets, far_planes, entity_rgb,
        )

    def _resize_raster(self, slots, entries, packets):
        if slots <= self.slot_capacity and entries <= self.entry_capacity and packets <= self.packet_capacity:
            return False
        self.slot_capacity = max(self.slot_capacity, 1 << (max(slots, 1) - 1).bit_length())
        self.entry_capacity = max(self.entry_capacity, 1 << (max(entries, 1) - 1).bit_length())
        self.packet_capacity = max(self.packet_capacity, 1 << (max(packets, 1) - 1).bit_length())
        return True

    def render(self, views: _BatchInputs) -> tuple[DeviceImage, ...]:
        """Return device images after the batch stream completes."""
        stream = torch.npu.current_stream(self.device)
        workspace = self._workspaces.get(stream)
        if workspace is None:
            workspace = _StreamWorkspace(self.device, stream)
            self._workspaces[stream] = workspace
        while True:
            batch = DeviceBatchFrame(
                self.scene, views.poses, views.world_from_camera, views.intrinsics, views.rays, self.light,
                width=views.width, height=views.height, slot_capacity=self.slot_capacity,
                entry_capacity=self.entry_capacity, packet_capacity=self.packet_capacity,
                cann_path=self.cann_path, vendor=self.vendor, workspace=workspace,
                cull_exempt_views=views.cull_exempt_views, camera_offsets=views.camera_offsets,
                far_planes=views.far_planes, entity_rgb=views.entity_rgb,
            )
            try:
                states = batch.launch()
            finally:
                batch.close()
            if self._resize_raster(max(s.slots for s in states), max(s.entries for s in states),
                                   max(s.packets for s in states)):
                continue
            for camera, state in zip(views.cameras, states, strict=True):
                state.check(camera)
            break
        h, w = views.height, views.width
        pixels = h * w
        rgb_h, rgb_w = h // batch.rgb_downsample, w // batch.rgb_downsample
        return tuple(
            DeviceImage(camera, batch.rgb[i, :batch.rgb_elements].reshape(rgb_h, rgb_w, 3),
                        batch.triangle[i, :pixels].reshape(h, w), batch.depth[i, :pixels].reshape(h, w))
            for i, camera in enumerate(views.cameras)
        )
