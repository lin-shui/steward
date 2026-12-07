#include "tensorutils_cce.h"
using namespace ascrip;
#include "robocasa_batch_pack_tile_spans_vec.h"


extern "C" __global__ __aicore__ void robocasa_batch_pack_tile_spans(GM_ADDR entries, GM_ADDR slot_geometry, GM_ADDR slot_info, GM_ADDR ranges_flat, GM_ADDR entry_extent, GM_ADDR directory, GM_ADDR entry_lanes, GM_ADDR geometry, GM_ADDR span_meta, GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    GET_TILING_DATA(tiling_data, tiling);
    const int32_t entry_capacity = tiling_data.entry_capacity;
    const int32_t slot_capacity = tiling_data.slot_capacity;
    const int32_t index_blocks = tiling_data.index_blocks;
    const int32_t row_pitch = tiling_data.row_pitch;
    const int32_t tiles_x = tiling_data.tiles_x;
    const int32_t tile_count = tiling_data.tile_count;
    const int32_t geometry_rows = tiling_data.geometry_rows;
    const int32_t span_rows = tiling_data.span_rows;
    const int32_t range_elements = tiling_data.range_elements;
    const int32_t views = tiling_data.views;
    if ASCEND_IS_AIV {
        robocasa_batch_pack_tile_spans_vec(entries, slot_geometry, slot_info, ranges_flat, entry_extent, directory, entry_lanes, geometry, span_meta, entry_capacity, slot_capacity, index_blocks, row_pitch, tiles_x, tile_count, geometry_rows, span_rows, range_elements, views, workspace);
    }
}
