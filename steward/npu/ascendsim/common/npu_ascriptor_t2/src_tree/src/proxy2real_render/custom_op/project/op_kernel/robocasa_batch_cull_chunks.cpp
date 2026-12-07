#include "tensorutils_cce.h"
using namespace ascrip;
#include "robocasa_batch_cull_chunks_vec.h"


extern "C" __global__ __aicore__ void robocasa_batch_cull_chunks(GM_ADDR owners, GM_ADDR centers, GM_ADDR radii, GM_ADDR poses, GM_ADDR world_from_camera, GM_ADDR camera, GM_ADDR scratch, GM_ADDR counts, GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    GET_TILING_DATA(tiling_data, tiling);
    const int32_t chunk_count = tiling_data.chunk_count;
    const int32_t pose_count = tiling_data.pose_count;
    const int32_t group_count = tiling_data.group_count;
    const int32_t views = tiling_data.views;
    if ASCEND_IS_AIV {
        robocasa_batch_cull_chunks_vec(owners, centers, radii, poses, world_from_camera, camera, scratch, counts, chunk_count, pose_count, group_count, views, workspace);
    }
}
