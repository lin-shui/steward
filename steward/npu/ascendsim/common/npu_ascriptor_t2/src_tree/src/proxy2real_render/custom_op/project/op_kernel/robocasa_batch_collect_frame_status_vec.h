#pragma once
#include "tensorutils_cce.h"
using namespace ascrip;

__aicore__ inline void robocasa_batch_collect_frame_status_vec(GM_ADDR slot_extent_, GM_ADDR entry_extent_, GM_ADDR packet_status_, GM_ADDR chunk_extent_, GM_ADDR shading_status_, GM_ADDR sampling_status_, GM_ADDR summary_, int32_t groups, int32_t views, GM_ADDR workspace)
{
    GMTensor<int32_t> slot_extent((__gm__ int32_t*)slot_extent_);
    GMTensor<int32_t> entry_extent((__gm__ int32_t*)entry_extent_);
    GMTensor<int32_t> packet_status((__gm__ int32_t*)packet_status_);
    GMTensor<int32_t> chunk_extent((__gm__ int32_t*)chunk_extent_);
    GMTensor<int32_t> shading_status((__gm__ int32_t*)shading_status_);
    GMTensor<int32_t> sampling_status((__gm__ int32_t*)sampling_status_);
    GMTensor<int32_t> summary((__gm__ int32_t*)summary_);
    SetAtomicNone();
    ResetMask();
    SetMaskNorm();
    const int32_t view = GetVecIdx();  // #1
    if (view < views) {  // #2 #79
        const GMTensor<int32_t> view_5 = shading_status[(view * (groups * 8))];  // #7
        const GMTensor<int32_t> view_6 = sampling_status[(view * (groups * 8))];  // #8
        const GMTensor<int32_t> view_7 = summary[(view * 8)];  // #9
        const Tensor<int32_t, Position::UB> shading((uint64_t)(0));  // #10
        const Tensor<int32_t, Position::UB> sampling((uint64_t)(2048));  // #11
        const Tensor<int32_t, Position::UB> result((uint64_t)(4096));  // #12
        int32_t shade_error_4_state = 0;  // #81
        int32_t texture_error_3_state = 0;  // #82
        for (int32_t base = 0; base < groups; base += 64) {  // #96
            const int32_t shade_error_carry = (int32_t)(shade_error_4_state);  // #83
            const int32_t texture_error_carry = (int32_t)(texture_error_3_state);  // #84
            const int32_t count = Min(64, groups - base);  // #15 #16
            const Tensor<int32_t, Position::UB> view_8 = shading;  // #17
            const GMTensor<int32_t> view_9 = shading_status[((view * (groups * 8)) + (base * 8))];  // #20
            gm_to_ub_pad(view_8, view_9, count, 32, 0, 0);  // #21
            const Tensor<int32_t, Position::UB> view_10 = sampling;  // #22
            const GMTensor<int32_t> view_11 = sampling_status[((view * (groups * 8)) + (base * 8))];  // #25
            gm_to_ub_pad(view_10, view_11, count, 32, 0, 0);  // #26
            PipeBarrier<PIPE_ALL>();  // #27
            int32_t shade_error_3_state = shade_error_carry;  // #85
            int32_t texture_error_2_state = texture_error_carry;  // #86
            for (int32_t group = 0; group < count; group += 1) {  // #91
                const int32_t shade_error_carry_1 = (int32_t)(shade_error_3_state);  // #87
                const int32_t texture_error_carry_1 = (int32_t)(texture_error_2_state);  // #88
                const int32_t shade_error_1 = shade_error_carry_1 | shading.load(group * 8);  // #29 #30 #31
                const int32_t shade_error_2 = shade_error_1 | shading.load((group * 8) + 1);  // #33 #34 #35 #36
                const int32_t texture_error_1 = texture_error_carry_1 | sampling.load(group * 8);  // #38 #39 #40
                shade_error_3_state = shade_error_2;  // #89
                texture_error_2_state = texture_error_1;  // #90
            }
            const int32_t shade_error_3 = (int32_t)(shade_error_3_state);  // #92
            const int32_t texture_error_2 = (int32_t)(texture_error_2_state);  // #93
            PipeBarrier<PIPE_ALL>();  // #43
            shade_error_4_state = shade_error_3;  // #94
            texture_error_3_state = texture_error_2;  // #95
        }
        const int32_t shade_error_4 = (int32_t)(shade_error_4_state);  // #97
        const int32_t texture_error_3 = (int32_t)(texture_error_3_state);  // #98
        result.store(0, (int32_t)(slot_extent.load(view * 8)));  // #47 #48 #50
        result.store(1, (int32_t)(entry_extent.load(view * 8)));  // #52 #53 #55
        result.store(2, (int32_t)(packet_status.load(view * 8)));  // #57 #58 #60
        result.store(3, (int32_t)(chunk_extent.load(view * 8)));  // #62 #63 #65
        result.store(4, (int32_t)(shade_error_4));  // #67
        result.store(5, (int32_t)(texture_error_3));  // #69
        result.store(6, (int32_t)(0));  // #72
        result.store(7, (int32_t)(0));  // #75
        PipeBarrier<PIPE_ALL>();  // #76
        ub_to_gm_pad(view_7, result, 1, 32, 0, 0);  // #77
        PipeBarrier<PIPE_ALL>();  // #78
    }
    return;  // #80
}
