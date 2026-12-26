"""The RGB-D segmentation pass renders without multisampling."""
from types import SimpleNamespace

import mujoco
import numpy as np

from steward.world.sim import WorldSim

# Two boxes side by side (geoms 1 and 3) and a small box far off (geom 2). A multisampled resolve
# averages the id colours of 1 and 3 along their shared edge, which decodes to 2.
XML = """<mujoco><visual><quality offsamples="4"/><global offwidth="160" offheight="120"/></visual>
<worldbody><light pos="0 0 3"/><camera name="top" pos="0.05 -0.6 0.9" xyaxes="0.96 0.28 0 -0.2 0.7 0.7"/>
<geom type="box" size="0.6 0.6 0.01" rgba="0.5 0.5 0.5 1"/>
<geom type="box" size="0.05 0.12 0.05" pos="-0.0487 0.0 0.06" rgba="1 0 0 1"/>
<geom type="box" size="0.02 0.02 0.02" pos="0.3 0.25 0.03" rgba="0 1 0 1"/>
<geom type="box" size="0.05 0.12 0.05" pos="0.0513 0.0 0.06" rgba="0 0 1 1"/>
</worldbody></mujoco>"""


def _ids(renderer, model, data):
    renderer.update_scene(data, camera="top")
    renderer.enable_segmentation_rendering()
    seg = renderer.render().copy()
    renderer.disable_segmentation_rendering()
    return np.where(seg[..., 1] == int(mujoco.mjtObj.mjOBJ_GEOM), seg[..., 0], -1)


def test_segmentation_renderer_has_no_multisampling_and_invents_no_ids():
    model = mujoco.MjModel.from_xml_string(XML)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    fake = SimpleNamespace(model=model, _renderers={})
    renderer = WorldSim._segmentation_renderer(fake, 160, 120)
    assert model.vis.quality.offsamples == 4  # restored for the colour pass
    assert WorldSim._segmentation_renderer(fake, 160, 120) is renderer  # cached with the others
    assert (160, 120, "segmentation") in fake._renderers
    ids = _ids(renderer, model, data)
    ys, xs = np.nonzero(ids == 2)
    assert len(xs) > 0
    # The far box projects to the image's right; with multisampling (offsamples=4) its id also shows
    # on about 17 pixels along the two boxes' edges, left of x=125. Without, none.
    assert xs.min() >= 125
    renderer.close()
