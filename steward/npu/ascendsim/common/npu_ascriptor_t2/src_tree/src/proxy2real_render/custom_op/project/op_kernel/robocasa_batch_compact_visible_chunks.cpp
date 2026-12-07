#include "tensorutils_cce.h"
using namespace ascrip;
#include "robocasa_batch_compact_visible_chunks_vec.h"


extern "C" __global__ __aicore__ void robocasa_batch_compact_visible_chunks(GM_ADDR scratch, GM_ADDR counts, GM_ADDR chunks, GM_ADDR extent, GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    GET_TILING_DATA(tiling_data, tiling);
    const int32_t group_count = tiling_data.group_count;
    const int32_t chunk_capacity = tiling_data.chunk_capacity;
    const int32_t views = tiling_data.views;
    if ASCEND_IS_AIV {
        robocasa_batch_compact_visible_chunks_vec(scratch, counts, chunks, extent, group_count, chunk_capacity, views, workspace);
    }
}
