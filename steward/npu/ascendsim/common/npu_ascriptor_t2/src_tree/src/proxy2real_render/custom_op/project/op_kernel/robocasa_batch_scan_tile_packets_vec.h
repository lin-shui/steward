#pragma once
#include "tensorutils_cce.h"
using namespace ascrip;

__aicore__ inline void robocasa_batch_scan_tile_packets_vec(GM_ADDR counts_, GM_ADDR ranges_flat_, GM_ADDR status_, int32_t tiles_x, int32_t tiles_y, int32_t count_pitch, int32_t range_elements, int32_t packet_capacity, int32_t views, GM_ADDR workspace)
{
    GMTensor<int32_t> counts((__gm__ int32_t*)counts_);
    GMTensor<int32_t> ranges_flat((__gm__ int32_t*)ranges_flat_);
    GMTensor<int32_t> status((__gm__ int32_t*)status_);
    SetAtomicNone();
    ResetMask();
    SetMaskNorm();
    SEvent<PIPE_V, PIPE_MTE3, 0, 0> ev_v_mte3_ready_1;  // guards totals #96
    SEvent<PIPE_MTE3, PIPE_V, 1, 0> ev_mte3_v_valid_1;  // guards totals #97
    SEvent<PIPE_V, PIPE_S, 0, 0> ev_v_s_ready_1;  // guards totals #102
    const int32_t view = GetVecIdx();  // #1
    if (view < views) {  // #2 #61
        const GMTensor<int32_t> view_2 = ranges_flat[(view * range_elements)];  // #4
        const GMTensor<int32_t> view_3 = status[(view * 8)];  // #5
        const Tensor<int32_t, Position::UB> tile_ranges((uint64_t)(0));  // #6
        const Tensor<int32_t, Position::UB> totals((uint64_t)(2048));  // #7
        int32_t packet_4_state = 0;  // #63
        int32_t span_total_4_state = 0;  // #64
        for (int32_t base = 0; base < range_elements; base += 512) {  // #86
            const int32_t packet_carry = (int32_t)(packet_4_state);  // #65
            const int32_t span_total_carry = (int32_t)(span_total_4_state);  // #66
            const int32_t length = Min(512, range_elements - base);  // #10 #11
            const int32_t shr = length >> 1;  // #12
            int32_t packet_3_state = packet_carry;  // #67
            int32_t span_total_3_state = span_total_carry;  // #68
            for (int32_t lane = 0; lane < shr; lane += 1) {  // #81
                const int32_t packet_carry_1 = (int32_t)(packet_3_state);  // #69
                const int32_t span_total_carry_1 = (int32_t)(span_total_3_state);  // #70
                const int32_t tile = (base >> 1) + lane;  // #13 #14
                const int32_t begin = Min(packet_carry_1, packet_capacity);  // #15
                const bool cmp_1 = tile < (tiles_y * tiles_x);  // #16 #17
                int32_t packet_2_state = 0;  // #71
                int32_t span_total_2_state = 0;  // #72
                if (cmp_1) {  // #34
                    const int32_t row = tile / tiles_x;  // #18
                    const int32_t col = tile - (row * tiles_x);  // #19 #20
                    const int32_t n = counts.load(((view * (tiles_y * count_pitch)) + (row * count_pitch)) + col);  // #22 #23 #24 #25 #26 #27
                    const int32_t packet_1 = packet_carry_1 + ((n + 7) >> 3);  // #28 #29 #30
                    const int32_t span_total_1 = span_total_carry_1 + n;  // #31
                    packet_2_state = packet_1;  // #73
                    span_total_2_state = span_total_1;  // #74
                } else {
                    packet_2_state = packet_carry_1;  // #75
                    span_total_2_state = span_total_carry_1;  // #76
                }
                const int32_t packet_2 = (int32_t)(packet_2_state);  // #77
                const int32_t span_total_2 = (int32_t)(span_total_2_state);  // #78
                const int32_t mul_5 = lane * 2;  // #35
                tile_ranges.store(mul_5, (int32_t)(begin));  // #37
                tile_ranges.store(mul_5 + 1, (int32_t)(Min(packet_2, packet_capacity)));  // #40 #38 #42
                packet_3_state = packet_2;  // #79
                span_total_3_state = span_total_2;  // #80
            }
            const int32_t packet_3 = (int32_t)(packet_3_state);  // #82
            const int32_t span_total_3 = (int32_t)(span_total_3_state);  // #83
            PipeBarrier<PIPE_ALL>();  // #45
            const GMTensor<int32_t> view_4 = ranges_flat[((view * range_elements) + base)];  // #48
            const Tensor<int32_t, Position::UB> view_5 = tile_ranges;  // #49
            const int32_t mul_7 = length * 4;  // #90
            const int32_t sub_4 = 512 - length;  // #94
            const int32_t idiv_1 = sub_4 / 8;  // #105
            const int32_t idiv_2 = sub_4 % 8;  // #106
            const bool idiv_3 = idiv_2 != 0;  // #107
            const bool idiv_4 = sub_4 < 0;  // #108
            const bool idiv_6 = idiv_4 != false;  // #110
            const bool idiv_7 = idiv_3 && idiv_6;  // #111
            const int32_t idiv_8 = (idiv_7) ? (1) : (0);  // #112
            const int32_t div_1 = idiv_1 - idiv_8;  // #95
            ub_to_gm_pad(view_4, view_5, 1, mul_7, div_1, (range_elements * 4) - mul_7);  // #92 #93 #50
            PipeBarrier<PIPE_ALL>();  // #51
            packet_4_state = packet_3;  // #84
            span_total_4_state = span_total_3;  // #85
        }
        const int32_t packet_4 = (int32_t)(packet_4_state);  // #87
        const int32_t span_total_4 = (int32_t)(span_total_4_state);  // #88
        ev_mte3_v_valid_1.wait();  // #98
        SetMaskCount();  // #54
        SetVectorMask(8);  // #54
        vector_dup(totals.ptr(), (int32_t)(0), (uint8_t)(1), (uint16_t)1, 1, (uint8_t)8, 0);  // #54
        SetMaskNorm();  // #54
        ResetMask();  // #54
        ev_v_s_ready_1.set();  // #103
        ev_v_s_ready_1.wait();  // #104
        totals.store(0, (int32_t)(packet_4));  // #56
        totals.store(1, (int32_t)(span_total_4));  // #58
        ev_v_mte3_ready_1.set();  // #99
        ev_v_mte3_ready_1.wait();  // #100
        ub_to_gm_pad(view_3, totals, 1, 32, 0, 0);  // #59
        ev_mte3_v_valid_1.set();  // #101
    }
    return;  // #62
}
