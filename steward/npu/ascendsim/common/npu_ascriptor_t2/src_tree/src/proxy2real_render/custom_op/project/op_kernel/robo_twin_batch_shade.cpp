#include "tensorutils_cce.h"
using namespace ascrip;
#include "robo_twin_batch_shade_vec.h"


extern "C" __global__ __aicore__ void robo_twin_batch_shade(GM_ADDR triangles, GM_ADDR depth, GM_ADDR vertices, GM_ADDR faces, GM_ADDR materials, GM_ADDR texture_ids, GM_ADDR world_from_camera, GM_ADDR cameras, GM_ADDR rays, GM_ADDR light, GM_ADDR mip_widths, GM_ADDR mip_heights, GM_ADDR mip_offsets, GM_ADDR level_counts, GM_ADDR atlas, GM_ADDR rgb, GM_ADDR shade_status, GM_ADDR sample_status, GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    GET_TILING_DATA(tiling_data, tiling);
    const int32_t rgb_pixels = tiling_data.rgb_pixels;
    const int32_t width = tiling_data.width;
    const int32_t pixel_pitch = tiling_data.pixel_pitch;
    const int32_t vertex_count = tiling_data.vertex_count;
    const int32_t vertex_pitch = tiling_data.vertex_pitch;
    const int32_t triangle_count = tiling_data.triangle_count;
    const int32_t ray_count = tiling_data.ray_count;
    const int32_t blocks = tiling_data.blocks;
    const int32_t mip_elements = tiling_data.mip_elements;
    const int32_t slot_count = tiling_data.slot_count;
    const int32_t mip_stride = tiling_data.mip_stride;
    const int64_t texture_elements = tiling_data.texture_elements;
    const int32_t rgb_pitch = tiling_data.rgb_pitch;
    const int32_t flip_v = tiling_data.flip_v;
    const int32_t views = tiling_data.views;
    if ASCEND_IS_AIV {
        robo_twin_batch_shade_vec(triangles, depth, vertices, faces, materials, texture_ids, world_from_camera, cameras, rays, light, mip_widths, mip_heights, mip_offsets, level_counts, atlas, rgb, shade_status, sample_status, rgb_pixels, width, pixel_pitch, vertex_count, vertex_pitch, triangle_count, ray_count, blocks, mip_elements, slot_count, mip_stride, texture_elements, rgb_pitch, flip_v, views, workspace);
    }
}
