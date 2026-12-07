#include "tensorutils_cce.h"
using namespace ascrip;
#include "robocasa_batch_prepare_shading_vec.h"


extern "C" __global__ __aicore__ void robocasa_batch_prepare_shading(GM_ADDR triangles, GM_ADDR vertices, GM_ADDR faces, GM_ADDR rgba, GM_ADDR mode, GM_ADDR textures, GM_ADDR uv, GM_ADDR directions, GM_ADDR slots, GM_ADDR rays, GM_ADDR light, GM_ADDR sf, GM_ADDR si, GM_ADDR status, GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    GET_TILING_DATA(tiling_data, tiling);
    const int32_t pixels = tiling_data.pixels;
    const int32_t vertex_count = tiling_data.vertex_count;
    const int32_t face_count = tiling_data.face_count;
    const int32_t attribute_count = tiling_data.attribute_count;
    const int32_t texture_count = tiling_data.texture_count;
    const int32_t ray_count = tiling_data.ray_count;
    const int32_t pitch = tiling_data.pitch;
    const int32_t blocks = tiling_data.blocks;
    const int32_t width = tiling_data.width;
    const int32_t triangle_count = tiling_data.triangle_count;
    const int32_t triangle_base = tiling_data.triangle_base;
    const int32_t face_base = tiling_data.face_base;
    const int32_t attribute_base = tiling_data.attribute_base;
    const int32_t pixel_pitch = tiling_data.pixel_pitch;
    const int32_t vertex_pitch = tiling_data.vertex_pitch;
    const int32_t views = tiling_data.views;
    if ASCEND_IS_AIV {
        robocasa_batch_prepare_shading_vec(triangles, vertices, faces, rgba, mode, textures, uv, directions, slots, rays, light, sf, si, status, pixels, vertex_count, face_count, attribute_count, texture_count, ray_count, pitch, blocks, width, triangle_count, triangle_base, face_base, attribute_base, pixel_pitch, vertex_pitch, views, workspace);
    }
}
