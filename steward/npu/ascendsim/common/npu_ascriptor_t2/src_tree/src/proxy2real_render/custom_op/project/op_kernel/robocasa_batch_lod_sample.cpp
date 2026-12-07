#include "tensorutils_cce.h"
using namespace ascrip;
#include "robocasa_batch_lod_sample_vec.h"


extern "C" __global__ __aicore__ void robocasa_batch_lod_sample(GM_ADDR sf, GM_ADDR si, GM_ADDR mip_widths, GM_ADDR mip_heights, GM_ADDR mip_offsets, GM_ADDR level_counts, GM_ADDR atlas, GM_ADDR rgb, GM_ADDR status, GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    GET_TILING_DATA(tiling_data, tiling);
    const int32_t pixels = tiling_data.pixels;
    const int32_t pitch = tiling_data.pitch;
    const int32_t blocks = tiling_data.blocks;
    const int32_t mip_elements = tiling_data.mip_elements;
    const int32_t slot_count = tiling_data.slot_count;
    const int32_t mip_stride = tiling_data.mip_stride;
    const int64_t texture_elements = tiling_data.texture_elements;
    const int32_t rgb_elements = tiling_data.rgb_elements;
    const int32_t rgb_pitch = tiling_data.rgb_pitch;
    const int32_t views = tiling_data.views;
    if ASCEND_IS_AIV {
        robocasa_batch_lod_sample_vec(sf, si, mip_widths, mip_heights, mip_offsets, level_counts, atlas, rgb, status, pixels, pitch, blocks, mip_elements, slot_count, mip_stride, texture_elements, rgb_elements, rgb_pitch, views, workspace);
    }
}
