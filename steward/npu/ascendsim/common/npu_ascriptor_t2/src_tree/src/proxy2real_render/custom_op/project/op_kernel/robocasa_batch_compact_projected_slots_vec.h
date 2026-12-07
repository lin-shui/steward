#pragma once
#include "tensorutils_cce.h"
using namespace ascrip;

__aicore__ inline void robocasa_batch_compact_projected_slots_vec(GM_ADDR scratch_f_, GM_ADDR scratch_i_, GM_ADDR ranges_, GM_ADDR sf_, GM_ADDR si_, int32_t scratch_capacity, int32_t group_count, int32_t slot_capacity, int32_t views, GM_ADDR workspace)
{
    GMTensor<float> scratch_f((__gm__ float*)scratch_f_);
    GMTensor<int32_t> scratch_i((__gm__ int32_t*)scratch_i_);
    GMTensor<int32_t> ranges((__gm__ int32_t*)ranges_);
    GMTensor<float> sf((__gm__ float*)sf_);
    GMTensor<int32_t> si((__gm__ int32_t*)si_);
    SetAtomicNone();
    ResetMask();
    SetMaskNorm();
    SEvent<PIPE_MTE2, PIPE_MTE3, 0, 0> ev_mte2_mte3_ready_1;  // guards staged_f, staged_i #90
    SEvent<PIPE_MTE3, PIPE_MTE2, 1, 0> ev_mte3_mte2_valid_1;  // guards staged_f, staged_i #91
    const int32_t core = GetVecIdx();  // #1
    const int32_t view = ascrip::FloorMod<int32_t>(core, views);  // #2
    const int32_t idiv_1 = core / views;  // #96
    const int32_t idiv_2 = core % views;  // #97
    const int32_t vec_count = GetVecNum();  // #4
    const int32_t sub_1 = ((vec_count + views) - 1) - view;  // #5 #6 #7
    const int32_t idiv_9 = sub_1 / views;  // #104
    const int32_t idiv_10 = sub_1 % views;  // #105
    const bool idiv_11 = idiv_10 != 0;  // #106
    const bool idiv_12 = sub_1 < 0;  // #107
    const bool idiv_14 = idiv_12 != false;  // #109
    const bool idiv_15 = idiv_11 && idiv_14;  // #110
    const int32_t idiv_16 = (idiv_15) ? (1) : (0);  // #111
    const int32_t workers = idiv_9 - idiv_16;  // #8
    const GMTensor<float> view_1 = scratch_f[(view * (11 * scratch_capacity))];  // #9
    const GMTensor<int32_t> view_2 = scratch_i[(view * (6 * scratch_capacity))];  // #10
    const GMTensor<float> view_4 = sf[(view * (11 * slot_capacity))];  // #12
    const GMTensor<int32_t> view_5 = si[(view * (6 * slot_capacity))];  // #13
    const Tensor<float, Position::UB> staged_f((uint64_t)(0));  // #14
    const Tensor<int32_t, Position::UB> staged_i((uint64_t)(2816));  // #15
    for (int32_t group = idiv_1; ((workers) > 0 ? group < group_count : group > group_count); group += workers) {  // #61
        const int32_t start = ranges.load((view * (group_count * 8)) + (group * 8));  // #17 #18 #19 #20 #21
        const int32_t end = ranges.load(((view * (group_count * 8)) + (group * 8)) + 1);  // #23 #24 #25 #26 #27 #28
        for (int32_t base = start; base < end; base += 64) {  // #60
            const int32_t length = Min(64, end - base);  // #29 #30
            const int32_t source = (group * 2048) + (base - start);  // #31 #32 #33
            const Tensor<float, Position::UB> view_6 = staged_f;  // #34
            const GMTensor<float> view_7 = scratch_f[((view * (11 * scratch_capacity)) + source)];  // #37
            const int32_t mul_7 = length * 4;  // #63
            const int32_t sub_9 = (scratch_capacity * 4) - mul_7;  // #65 #66
            const int32_t sub_10 = 64 - length;  // #67
            const int32_t idiv_17 = sub_10 / 8;  // #112
            const int32_t idiv_18 = sub_10 % 8;  // #113
            const bool idiv_19 = idiv_18 != 0;  // #114
            const bool idiv_20 = sub_10 < 0;  // #115
            const bool idiv_22 = idiv_20 != false;  // #117
            const bool idiv_23 = idiv_19 && idiv_22;  // #118
            const int32_t idiv_24 = (idiv_23) ? (1) : (0);  // #119
            const int32_t div_1 = idiv_17 - idiv_24;  // #68
            ev_mte3_mte2_valid_1.wait();  // #92
            gm_to_ub_pad(view_6, view_7, 11, mul_7, sub_9, div_1);  // #38
            const Tensor<int32_t, Position::UB> view_8 = staged_i;  // #39
            const GMTensor<int32_t> view_9 = scratch_i[((view * (6 * scratch_capacity)) + source)];  // #42
            gm_to_ub_pad(view_8, view_9, 6, mul_7, sub_9, div_1);  // #43
            const GMTensor<float> view_10 = sf[((view * (11 * slot_capacity)) + base)];  // #46
            const Tensor<float, Position::UB> view_11 = staged_f;  // #47
            const int32_t sub_15 = (slot_capacity * 4) - mul_7;  // #79 #80
            ev_mte2_mte3_ready_1.set();  // #93
            ev_mte2_mte3_ready_1.wait();  // #94
            ub_to_gm_pad(view_10, view_11, 11, mul_7, div_1, sub_15);  // #48
            const GMTensor<int32_t> view_12 = si[((view * (6 * slot_capacity)) + base)];  // #51
            const Tensor<int32_t, Position::UB> view_13 = staged_i;  // #52
            ub_to_gm_pad(view_12, view_13, 6, mul_7, div_1, sub_15);  // #53
            ev_mte3_mte2_valid_1.set();  // #95
        }
    }
    return;  // #59
}
