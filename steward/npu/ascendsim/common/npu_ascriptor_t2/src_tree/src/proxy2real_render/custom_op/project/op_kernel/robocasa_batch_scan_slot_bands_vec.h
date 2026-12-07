#pragma once
#include "tensorutils_cce.h"
using namespace ascrip;

__aicore__ inline void robocasa_batch_scan_slot_bands_vec(GM_ADDR counts_, GM_ADDR group_ranges_, GM_ADDR entry_extent_, int32_t group_count, int32_t entry_capacity, int32_t views, GM_ADDR workspace)
{
    GMTensor<int32_t> counts((__gm__ int32_t*)counts_);
    GMTensor<int32_t> group_ranges((__gm__ int32_t*)group_ranges_);
    GMTensor<int32_t> entry_extent((__gm__ int32_t*)entry_extent_);
    SetAtomicNone();
    ResetMask();
    SetMaskNorm();
    SEvent<PIPE_MTE2, PIPE_S, 0, 0> ev_mte2_s_ready_1;  // guards incoming #76
    SEvent<PIPE_V, PIPE_MTE3, 0, 0> ev_v_mte3_ready_1;  // guards outgoing, result #79
    SEvent<PIPE_MTE3, PIPE_V, 1, 0> ev_mte3_v_valid_1;  // guards outgoing, result #80
    SEvent<PIPE_V, PIPE_S, 0, 0> ev_v_s_ready_1;  // guards outgoing, result #89
    const int32_t view = GetVecIdx();  // #1
    if (view < views) {  // #2 #56
        const GMTensor<int32_t> view_1 = counts[(view * (group_count * 8))];  // #3
        const GMTensor<int32_t> view_2 = group_ranges[(view * (group_count * 8))];  // #4
        const GMTensor<int32_t> view_3 = entry_extent[(view * 8)];  // #5
        const Tensor<int32_t, Position::UB> incoming((uint64_t)(0));  // #6
        const Tensor<int32_t, Position::UB> outgoing((uint64_t)(2048));  // #7
        const Tensor<int32_t, Position::UB> result((uint64_t)(4096));  // #8
        ev_mte3_v_valid_1.wait();  // #81
        SetMaskCount();  // #11
        SetVectorMask(512);  // #11
        vector_dup(outgoing.ptr(), (int32_t)(0), (uint8_t)(8), (uint16_t)1, 1, (uint8_t)8, 0);  // #11
        SetMaskNorm();  // #11
        ResetMask();  // #11
        int32_t candidates_3_state = 0;  // #58
        int32_t offset_3_state = 0;  // #59
        ev_v_mte3_ready_1.set();  // #82
        ev_v_mte3_ready_1.wait();  // #83
        ev_v_s_ready_1.set();  // #90
        ev_v_s_ready_1.wait();  // #91
        for (int32_t base = 0; base < group_count; base += 64) {  // #73
            const int32_t candidates_carry = (int32_t)(candidates_3_state);  // #60
            const int32_t offset_carry = (int32_t)(offset_3_state);  // #61
            const int32_t length = Min(64, group_count - base);  // #12 #13
            const Tensor<int32_t, Position::UB> view_4 = incoming;  // #14
            const GMTensor<int32_t> view_5 = counts[((view * (group_count * 8)) + (base * 8))];  // #17
            gm_to_ub_pad(view_4, view_5, length, 32, 0, 0);  // #18
            PipeBarrier<PIPE_ALL>();  // #19
            int32_t candidates_2_state = candidates_carry;  // #62
            int32_t offset_2_state = offset_carry;  // #63
            ev_mte2_s_ready_1.set();  // #77
            ev_mte2_s_ready_1.wait();  // #78
            for (int32_t lane = 0; lane < length; lane += 1) {  // #68
                const int32_t candidates_carry_1 = (int32_t)(candidates_2_state);  // #64
                const int32_t offset_carry_1 = (int32_t)(offset_2_state);  // #65
                const int32_t bands = incoming.load(lane * 8);  // #21 #22
                const int32_t start = Min(offset_carry_1, entry_capacity);  // #23
                const int32_t offset_1 = offset_carry_1 + (((bands + 7) >> 3) << 3);  // #24 #25 #26 #27
                const int32_t candidates_1 = candidates_carry_1 + bands;  // #28
                const int32_t mul_1 = lane * 8;  // #30
                outgoing.store(mul_1, (int32_t)(start));  // #31
                outgoing.store(mul_1 + 1, (int32_t)(Min(offset_1, entry_capacity)));  // #35 #32 #36
                candidates_2_state = candidates_1;  // #66
                offset_2_state = offset_1;  // #67
            }
            const int32_t candidates_2 = (int32_t)(candidates_2_state);  // #69
            const int32_t offset_2 = (int32_t)(offset_2_state);  // #70
            PipeBarrier<PIPE_ALL>();  // #39
            const GMTensor<int32_t> view_6 = group_ranges[((view * (group_count * 8)) + (base * 8))];  // #42
            const Tensor<int32_t, Position::UB> view_7 = outgoing;  // #43
            ub_to_gm_pad(view_6, view_7, length, 32, 0, 0);  // #44
            PipeBarrier<PIPE_ALL>();  // #45
            candidates_3_state = candidates_2;  // #71
            offset_3_state = offset_2;  // #72
        }
        const int32_t candidates_3 = (int32_t)(candidates_3_state);  // #74
        const int32_t offset_3 = (int32_t)(offset_3_state);  // #75
        ev_mte3_v_valid_1.set();  // #84
        ev_mte3_v_valid_1.wait();  // #85
        SetMaskCount();  // #48
        SetVectorMask(8);  // #48
        vector_dup(result.ptr(), (int32_t)(0), (uint8_t)(1), (uint16_t)1, 1, (uint8_t)8, 0);  // #48
        SetMaskNorm();  // #48
        ResetMask();  // #48
        PipeBarrier<PIPE_ALL>();  // #49
        ev_v_s_ready_1.set();  // #92
        ev_v_s_ready_1.wait();  // #93
        result.store(0, (int32_t)(offset_3));  // #51
        result.store(1, (int32_t)(candidates_3));  // #53
        ev_v_mte3_ready_1.set();  // #86
        ev_v_mte3_ready_1.wait();  // #87
        ub_to_gm_pad(view_3, result, 1, 32, 0, 0);  // #54
        ev_mte3_v_valid_1.set();  // #88
    }
    return;  // #57
}
