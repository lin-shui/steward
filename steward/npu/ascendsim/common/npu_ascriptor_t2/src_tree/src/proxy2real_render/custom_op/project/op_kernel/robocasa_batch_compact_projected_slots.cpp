#include "tensorutils_cce.h"
using namespace ascrip;
#include "robocasa_batch_compact_projected_slots_vec.h"


extern "C" __global__ __aicore__ void robocasa_batch_compact_projected_slots(GM_ADDR scratch_f, GM_ADDR scratch_i, GM_ADDR ranges, GM_ADDR sf, GM_ADDR si, GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    GET_TILING_DATA(tiling_data, tiling);
    const int32_t scratch_capacity = tiling_data.scratch_capacity;
    const int32_t group_count = tiling_data.group_count;
    const int32_t slot_capacity = tiling_data.slot_capacity;
    const int32_t views = tiling_data.views;
    if ASCEND_IS_AIV {
        robocasa_batch_compact_projected_slots_vec(scratch_f, scratch_i, ranges, sf, si, scratch_capacity, group_count, slot_capacity, views, workspace);
    }
}
