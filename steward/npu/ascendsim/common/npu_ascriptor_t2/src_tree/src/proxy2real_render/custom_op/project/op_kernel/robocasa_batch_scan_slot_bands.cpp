#include "tensorutils_cce.h"
using namespace ascrip;
#include "robocasa_batch_scan_slot_bands_vec.h"


extern "C" __global__ __aicore__ void robocasa_batch_scan_slot_bands(GM_ADDR counts, GM_ADDR group_ranges, GM_ADDR entry_extent, GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    GET_TILING_DATA(tiling_data, tiling);
    const int32_t group_count = tiling_data.group_count;
    const int32_t entry_capacity = tiling_data.entry_capacity;
    const int32_t views = tiling_data.views;
    if ASCEND_IS_AIV {
        robocasa_batch_scan_slot_bands_vec(counts, group_ranges, entry_extent, group_count, entry_capacity, views, workspace);
    }
}
