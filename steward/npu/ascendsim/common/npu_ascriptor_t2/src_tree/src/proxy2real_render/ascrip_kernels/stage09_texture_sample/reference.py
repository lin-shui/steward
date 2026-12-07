"""Sample textures and quantize MODE1 color."""

import torch

def _bilinear(buf, th, tw, offset, u, v, wrap, mask):
    x = u * tw.to(torch.float32) - 0.5
    y = v * th.to(torch.float32) - 0.5
    x0f, y0f = torch.floor(x), torch.floor(y)
    ax, ay = x - x0f, y - y0f
    tw, th = tw.to(torch.int32), th.to(torch.int32)
    x0, y0 = x0f.to(torch.int32), y0f.to(torch.int32)
    def wrapi(x, width):
        return torch.where(x < 0, x + width, torch.where(x >= width, x - width, x))
    def coord(x, width):
        return torch.where(wrap, wrapi(x, width), torch.minimum(torch.maximum(x, torch.zeros_like(x)), width - 1))
    xa, xb = coord(x0, tw), coord(x0 + 1, tw)
    ya, yb = coord(y0, th), coord(y0 + 1, th)
    offset = offset.to(torch.int64)
    i00 = (offset + (ya * tw + xa)) * 3
    i01 = (offset + (ya * tw + xb)) * 3
    i10 = (offset + (yb * tw + xa)) * 3
    i11 = (offset + (yb * tw + xb)) * 3
    flat = buf.reshape(-1)
    def load(index):
        invalid = mask & ((index < 0) | (index >= flat.numel()))
        if bool(invalid.any().item()):
            raise RuntimeError('Active texture index out of range; never clamp an active index')
        safe = torch.where(mask, index, torch.zeros_like(index))
        value = flat[safe]
        return torch.where(mask, value, torch.zeros_like(value))
    result = []
    for ch in range(3):
        result.append((load(i00 + ch) * (1 - ax) + load(i01 + ch) * ax) * (1 - ay)
                      + (load(i10 + ch) * (1 - ax) + load(i11 + ch) * ax) * ay)
    return result


def sample_mode1(shade, mips, materials, camera):
    """Sample the two mips and quantize albedo before applying MODE1 lighting."""
    level0, level1 = mips.levels.unbind(dim=1)
    u, v = mips.uv.unbind(dim=1)
    slot, wrap, textured = shade.slot, shade.mode != 2, shade.mode > 0

    def sample(level, active):
        size_y = materials["lh"][slot, level]
        size_x = materials["lw"][slot, level]
        offset = materials["loff"][slot, level]
        return torch.stack(_bilinear(materials["buf"], size_y, size_x, offset, u, v, wrap, active), dim=1)

    lower = sample(level0, textured)
    upper = sample(level1, textured & (mips.blend != 0))
    blend = mips.blend[:, None]
    texel = lower * (1 - blend) + upper * blend
    albedo = torch.where(textured[:, None], shade.albedo * texel, shade.albedo)
    albedo_u8 = (albedo.clamp(0, 1) * 255 + 0.5).to(torch.uint8)
    lit = (albedo_u8.float() * shade.light[:, None]).clamp(max=255)
    rgb = torch.zeros((camera.width * camera.height, 3), dtype=torch.uint8, device=lit.device)
    rgb[shade.pixel] = (lit + 0.5).to(torch.uint8)
    return rgb.reshape(camera.height, camera.width, 3)
