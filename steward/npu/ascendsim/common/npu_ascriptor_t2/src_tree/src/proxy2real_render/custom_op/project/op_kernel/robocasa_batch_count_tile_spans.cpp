#include "tensorutils_cce.h"
using namespace ascrip;
#include "robocasa_batch_count_tile_spans_vec.h"


extern "C" __global__ __aicore__ void robocasa_batch_count_tile_spans(GM_ADDR entries, GM_ADDR entry_extent, GM_ADDR directory, GM_ADDR entry_lanes, GM_ADDR counts, GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    GET_TILING_DATA(tiling_data, tiling);
    const int32_t entry_capacity = tiling_data.entry_capacity;
    const int32_t index_blocks = tiling_data.index_blocks;
    const int32_t tiles_x = tiling_data.tiles_x;
    const int32_t tiles_y = tiling_data.tiles_y;
    const int32_t row_pitch = tiling_data.row_pitch;
    const int32_t count_pitch = tiling_data.count_pitch;
    const int32_t views = tiling_data.views;
    if ASCEND_IS_AIV {
        robocasa_batch_count_tile_spans_vec(entries, entry_extent, directory, entry_lanes, counts, entry_capacity, index_blocks, tiles_x, tiles_y, row_pitch, count_pitch, views, workspace);
    }
}
