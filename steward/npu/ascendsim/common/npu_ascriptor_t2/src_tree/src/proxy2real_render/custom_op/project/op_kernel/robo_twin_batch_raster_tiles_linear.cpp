#include "tensorutils_cce.h"
using namespace ascrip;
#include "robo_twin_batch_raster_tiles_linear_vec.h"


extern "C" __global__ __aicore__ void robo_twin_batch_raster_tiles_linear(GM_ADDR ranges_flat, GM_ADDR geometry, GM_ADDR span_meta, GM_ADDR depth_bits, GM_ADDR triangle, GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    GET_TILING_DATA(tiling_data, tiling);
    const int32_t tile_count = tiling_data.tile_count;
    const int32_t tiles_x = tiling_data.tiles_x;
    const int32_t geometry_rows = tiling_data.geometry_rows;
    const int32_t span_rows = tiling_data.span_rows;
    const int32_t height = tiling_data.height;
    const int32_t width = tiling_data.width;
    const int32_t range_elements = tiling_data.range_elements;
    const int32_t pixel_pitch = tiling_data.pixel_pitch;
    const int32_t views = tiling_data.views;
    if ASCEND_IS_AIV {
        robo_twin_batch_raster_tiles_linear_vec(ranges_flat, geometry, span_meta, depth_bits, triangle, tile_count, tiles_x, geometry_rows, span_rows, height, width, range_elements, pixel_pitch, views, workspace);
    }
}
