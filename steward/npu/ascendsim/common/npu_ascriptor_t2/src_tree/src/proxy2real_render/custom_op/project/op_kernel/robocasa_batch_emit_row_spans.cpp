#include "tensorutils_cce.h"
using namespace ascrip;
#include "robocasa_batch_emit_row_spans_vec.h"


extern "C" __global__ __aicore__ void robocasa_batch_emit_row_spans(GM_ADDR slot_geometry, GM_ADDR slot_info, GM_ADDR group_ranges, GM_ADDR slot_extent, GM_ADDR entries, GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    GET_TILING_DATA(tiling_data, tiling);
    const int32_t slot_capacity = tiling_data.slot_capacity;
    const int32_t group_count = tiling_data.group_count;
    const int32_t entry_capacity = tiling_data.entry_capacity;
    const int32_t max_side = tiling_data.max_side;
    const int32_t views = tiling_data.views;
    if ASCEND_IS_AIV {
        robocasa_batch_emit_row_spans_vec(slot_geometry, slot_info, group_ranges, slot_extent, entries, slot_capacity, group_count, entry_capacity, max_side, views, workspace);
    }
}
