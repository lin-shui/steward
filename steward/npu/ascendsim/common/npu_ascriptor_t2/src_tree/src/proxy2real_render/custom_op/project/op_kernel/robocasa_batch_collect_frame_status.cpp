#include "tensorutils_cce.h"
using namespace ascrip;
#include "robocasa_batch_collect_frame_status_vec.h"


extern "C" __global__ __aicore__ void robocasa_batch_collect_frame_status(GM_ADDR slot_extent, GM_ADDR entry_extent, GM_ADDR packet_status, GM_ADDR chunk_extent, GM_ADDR shading_status, GM_ADDR sampling_status, GM_ADDR summary, GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    GET_TILING_DATA(tiling_data, tiling);
    const int32_t groups = tiling_data.groups;
    const int32_t views = tiling_data.views;
    if ASCEND_IS_AIV {
        robocasa_batch_collect_frame_status_vec(slot_extent, entry_extent, packet_status, chunk_extent, shading_status, sampling_status, summary, groups, views, workspace);
    }
}
