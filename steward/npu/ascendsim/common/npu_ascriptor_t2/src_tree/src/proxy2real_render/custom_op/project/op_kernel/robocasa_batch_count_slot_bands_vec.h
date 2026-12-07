#pragma once
#include "tensorutils_cce.h"
using namespace ascrip;

__aicore__ inline void robocasa_batch_count_slot_bands_vec(GM_ADDR slot_info_, GM_ADDR slot_extent_, GM_ADDR counts_, int32_t slot_capacity, int32_t group_count, int32_t views, GM_ADDR workspace)
{
    GMTensor<int32_t> slot_info((__gm__ int32_t*)slot_info_);
    GMTensor<int32_t> slot_extent((__gm__ int32_t*)slot_extent_);
    GMTensor<int32_t> counts((__gm__ int32_t*)counts_);
    SetAtomicNone();
    ResetMask();
    SetMaskNorm();
    SEvent<PIPE_MTE2, PIPE_S, 0, 0> ev_mte2_s_ready_1;  // guards heights #67
    SEvent<PIPE_V, PIPE_MTE3, 0, 0> ev_v_mte3_ready_1;  // guards result #70
    SEvent<PIPE_MTE3, PIPE_V, 1, 0> ev_mte3_v_valid_1;  // guards result #71
    SEvent<PIPE_V, PIPE_S, 0, 0> ev_v_s_ready_1;  // guards result #76
    const int32_t core = GetVecIdx();  // #1
    const int32_t view = ascrip::FloorMod<int32_t>(core, views);  // #2
    const int32_t idiv_1 = core / views;  // #79
    const int32_t idiv_2 = core % views;  // #80
    const int32_t vec_count = GetVecNum();  // #4
    const int32_t sub_1 = ((vec_count + views) - 1) - view;  // #5 #6 #7
    const int32_t idiv_9 = sub_1 / views;  // #87
    const int32_t idiv_10 = sub_1 % views;  // #88
    const bool idiv_11 = idiv_10 != 0;  // #89
    const bool idiv_12 = sub_1 < 0;  // #90
    const bool idiv_14 = idiv_12 != false;  // #92
    const bool idiv_15 = idiv_11 && idiv_14;  // #93
    const int32_t idiv_16 = (idiv_15) ? (1) : (0);  // #94
    const int32_t workers = idiv_9 - idiv_16;  // #8
    const GMTensor<int32_t> view_1 = slot_info[(view * (6 * slot_capacity))];  // #9
    const GMTensor<int32_t> view_3 = counts[(view * (group_count * 8))];  // #11
    const Tensor<int32_t, Position::UB> heights((uint64_t)(0));  // #12
    const Tensor<int32_t, Position::UB> result((uint64_t)(1024));  // #13
    const int32_t slot_count = Min(slot_extent.load(view * 8), slot_capacity);  // #15 #16 #17
    ev_mte3_v_valid_1.wait();  // #72
    SetMaskCount();  // #18
    SetVectorMask(8);  // #18
    vector_dup(result.ptr(), (int32_t)(0), (uint8_t)(1), (uint16_t)1, 1, (uint8_t)8, 0);  // #18
    SetMaskNorm();  // #18
    ResetMask();  // #18
    ev_v_mte3_ready_1.set();  // #73
    ev_v_mte3_ready_1.wait();  // #74
    ev_v_s_ready_1.set();  // #77
    ev_v_s_ready_1.wait();  // #78
    for (int32_t group = idiv_1; ((workers) > 0 ? group < group_count : group > group_count); group += workers) {  // #59
        const int32_t start = group * 256;  // #19
        const bool cmp = start < slot_count;  // #21
        int32_t bands_3_state = 0;  // #50
        if (cmp) {  // #37
            const GMTensor<int32_t> view_4 = slot_info[(((view * (6 * slot_capacity)) + (5 * slot_capacity)) + start)];  // #24
            gm_to_ub_pad(heights, view_4, 1, 1024, (slot_capacity * 4) - 1024, 0);  // #63 #64 #25
            const int32_t min_ = Min(256, slot_count - start);  // #26 #27
            int32_t bands_2_state = 0;  // #51
            ev_mte2_s_ready_1.set();  // #68
            ev_mte2_s_ready_1.wait();  // #69
            for (int32_t lane = 0; lane < min_; lane += 1) {  // #54
                const int32_t bands_carry = (int32_t)(bands_2_state);  // #52
                const int32_t bh = heights.load(lane);  // #29
                bands_2_state = bands_carry + ((bh + 3) >> 2);  // #30 #31 #32 #53
            }
            bands_3_state = (int32_t)(bands_2_state);  // #55 #56
        } else {
            bands_3_state = 0;  // #57
        }
        const int32_t bands_3 = (int32_t)(bands_3_state);  // #58
        PipeBarrier<PIPE_ALL>();  // #38
        result.store(0, (int32_t)(bands_3));  // #40
        const GMTensor<int32_t> view_5 = counts[((view * (group_count * 8)) + (group * 8))];  // #43
        ub_to_gm_pad(view_5, result, 1, 32, 0, 0);  // #44
        PipeBarrier<PIPE_ALL>();  // #45
    }
    ev_mte3_v_valid_1.set();  // #75
    return;  // #49
}
