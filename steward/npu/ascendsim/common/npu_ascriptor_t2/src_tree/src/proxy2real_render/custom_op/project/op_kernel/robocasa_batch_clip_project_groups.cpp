#include "tensorutils_cce.h"
using namespace ascrip;
#include "robocasa_batch_clip_project_groups_vec.h"


extern "C" __global__ __aicore__ void robocasa_batch_clip_project_groups(GM_ADDR chunks, GM_ADDR chunk_extent, GM_ADDR faces, GM_ADDR vertices, GM_ADDR exempt, GM_ADDR camera, GM_ADDR scratch_f, GM_ADDR scratch_i, GM_ADDR counts, GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    GET_TILING_DATA(tiling_data, tiling);
    const int32_t chunk_capacity = tiling_data.chunk_capacity;
    const int32_t face_capacity = tiling_data.face_capacity;
    const int32_t vertex_count = tiling_data.vertex_count;
    const int32_t attribute_capacity = tiling_data.attribute_capacity;
    const int32_t scratch_capacity = tiling_data.scratch_capacity;
    const int32_t group_count = tiling_data.group_count;
    const int32_t face_base = tiling_data.face_base;
    const int32_t triangle_count = tiling_data.triangle_count;
    const int32_t triangle_base = tiling_data.triangle_base;
    const int32_t attribute_base = tiling_data.attribute_base;
    const int32_t vertex_pitch = tiling_data.vertex_pitch;
    const int32_t views = tiling_data.views;
    const int32_t exempt_views = tiling_data.exempt_views;
    if ASCEND_IS_AIV {
        robocasa_batch_clip_project_groups_vec(chunks, chunk_extent, faces, vertices, exempt, camera, scratch_f, scratch_i, counts, chunk_capacity, face_capacity, vertex_count, attribute_capacity, scratch_capacity, group_count, face_base, triangle_count, triangle_base, attribute_base, vertex_pitch, views, exempt_views, workspace);
    }
}
