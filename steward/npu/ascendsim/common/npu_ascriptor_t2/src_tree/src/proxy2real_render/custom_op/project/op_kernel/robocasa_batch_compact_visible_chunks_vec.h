#pragma once
#include "tensorutils_cce.h"
using namespace ascrip;

__aicore__ inline void robocasa_batch_compact_visible_chunks_vec(GM_ADDR scratch_, GM_ADDR counts_, GM_ADDR chunks_, GM_ADDR extent_, int32_t group_count, int32_t chunk_capacity, int32_t views, GM_ADDR workspace)
{
    GMTensor<int32_t> scratch((__gm__ int32_t*)scratch_);
    GMTensor<int32_t> counts((__gm__ int32_t*)counts_);
    GMTensor<int32_t> chunks((__gm__ int32_t*)chunks_);
    GMTensor<int32_t> extent((__gm__ int32_t*)extent_);
    SetAtomicNone();
    ResetMask();
    SetMaskNorm();
    const int32_t view = GetVecIdx();  // #1
    if (view < views) {  // #2 #70
        const GMTensor<int32_t> view_1 = scratch[(view * (group_count * 256))];  // #3
        const GMTensor<int32_t> view_3 = chunks[(view * chunk_capacity)];  // #5
        const GMTensor<int32_t> view_4 = extent[(view * 8)];  // #6
        const Tensor<int32_t, Position::UB> incoming((uint64_t)(0));  // #7
        const Tensor<int32_t, Position::UB> outgoing((uint64_t)(1024));  // #8
        const Tensor<int32_t, Position::UB> count_row((uint64_t)(2048));  // #9
        SetMaskCount();  // #12
        SetVectorMask(8);  // #12
        vector_dup(count_row.ptr(), (int32_t)(0), (uint8_t)(1), (uint16_t)1, 1, (uint8_t)8, 0);  // #12
        SetMaskNorm();  // #12
        ResetMask();  // #12
        PipeBarrier<PIPE_ALL>();  // #13
        int32_t emitted_5_state = 0;  // #72
        int32_t used_6_state = 0;  // #73
        for (int32_t group = 0; group < group_count; group += 1) {  // #103
            const int32_t emitted_carry = (int32_t)(emitted_5_state);  // #74
            const int32_t used_carry = (int32_t)(used_6_state);  // #75
            const int32_t count = counts.load((view * (group_count * 8)) + (group * 8));  // #15 #16 #17 #18 #19
            const bool cmp_1 = count > 0;  // #20
            int32_t emitted_4_state = 0;  // #76
            int32_t used_5_state = 0;  // #77
            if (cmp_1) {  // #48
                const int32_t idiv_1 = count / 8;  // #116
                const int32_t idiv_2 = count % 8;  // #117
                const bool idiv_3 = idiv_2 != 0;  // #118
                const bool idiv_4 = count < 0;  // #119
                const bool idiv_6 = idiv_4 == false;  // #121
                const bool idiv_7 = idiv_3 && idiv_6;  // #122
                const int32_t idiv_8 = (idiv_7) ? (1) : (0);  // #123
                const int32_t idiv_9 = idiv_1 + idiv_8;  // #124
                const int32_t aligned = idiv_9 * 8;  // #21
                const Tensor<int32_t, Position::UB> view_5 = incoming;  // #22
                const GMTensor<int32_t> view_6 = scratch[((view * (group_count * 256)) + (group * 256))];  // #23
                gm_to_ub_pad(view_5, view_6, 1, aligned * 4, 0, 0);  // #107 #24
                PipeBarrier<PIPE_ALL>();  // #25
                int32_t emitted_3_state = emitted_carry;  // #78
                int32_t used_4_state = used_carry;  // #79
                for (int32_t lane = 0; lane < count; lane += 1) {  // #92
                    const int32_t emitted_carry_1 = (int32_t)(emitted_3_state);  // #80
                    const int32_t used_carry_1 = (int32_t)(used_4_state);  // #81
                    const int32_t chunk = incoming.load(lane);  // #27
                    outgoing.store(used_carry_1, (int32_t)(chunk));  // #29
                    const int32_t used_1 = used_carry_1 + 1;  // #30
                    const bool cmp_2 = used_1 == 256;  // #31
                    int32_t emitted_2_state = 0;  // #82
                    int32_t used_3_state = 0;  // #83
                    if (cmp_2) {  // #43
                        PipeBarrier<PIPE_ALL>();  // #32
                        const GMTensor<int32_t> view_7 = chunks[((view * chunk_capacity) + emitted_carry_1)];  // #35
                        const Tensor<int32_t, Position::UB> view_8 = outgoing;  // #36
                        ub_to_gm_pad(view_7, view_8, 1, 1024, 0, 0);  // #37
                        PipeBarrier<PIPE_ALL>();  // #38
                        emitted_2_state = emitted_carry_1 + 256;  // #33 #84
                        used_3_state = 0;  // #85
                    } else {
                        emitted_2_state = emitted_carry_1;  // #86
                        used_3_state = used_1;  // #87
                    }
                    const int32_t emitted_2 = (int32_t)(emitted_2_state);  // #88
                    const int32_t used_3 = (int32_t)(used_3_state);  // #89
                    emitted_3_state = emitted_2;  // #90
                    used_4_state = used_3;  // #91
                }
                const int32_t emitted_3 = (int32_t)(emitted_3_state);  // #93
                const int32_t used_4 = (int32_t)(used_4_state);  // #94
                emitted_4_state = emitted_3;  // #95
                used_5_state = used_4;  // #96
            } else {
                emitted_4_state = emitted_carry;  // #97
                used_5_state = used_carry;  // #98
            }
            const int32_t emitted_4 = (int32_t)(emitted_4_state);  // #99
            const int32_t used_5 = (int32_t)(used_5_state);  // #100
            emitted_5_state = emitted_4;  // #101
            used_6_state = used_5;  // #102
        }
        const int32_t emitted_5 = (int32_t)(emitted_5_state);  // #104
        const int32_t used_6 = (int32_t)(used_6_state);  // #105
        const int32_t idiv_10 = used_6 / 8;  // #125
        const int32_t idiv_11 = used_6 % 8;  // #126
        const bool idiv_12 = idiv_11 != 0;  // #127
        const bool idiv_13 = used_6 < 0;  // #128
        const bool idiv_15 = idiv_13 == false;  // #130
        const bool idiv_16 = idiv_12 && idiv_15;  // #131
        const int32_t idiv_17 = (idiv_16) ? (1) : (0);  // #132
        const int32_t idiv_18 = idiv_10 + idiv_17;  // #133
        const int32_t aligned_1 = idiv_18 * 8;  // #51
        for (int32_t lane_1 = used_6; lane_1 < aligned_1; lane_1 += 1) {  // #106
            outgoing.store(lane_1, (int32_t)(-1));  // #54
        }
        count_row.store(0, (int32_t)(emitted_5 + used_6));  // #57 #59
        PipeBarrier<PIPE_ALL>();  // #60
        if (aligned_1 > 0) {  // #61 #67
            const GMTensor<int32_t> view_9 = chunks[((view * chunk_capacity) + emitted_5)];  // #64
            const Tensor<int32_t, Position::UB> view_10 = outgoing;  // #65
            ub_to_gm_pad(view_9, view_10, 1, aligned_1 * 4, 0, 0);  // #113 #66
        }
        ub_to_gm_pad(view_4, count_row, 1, 32, 0, 0);  // #68
        PipeBarrier<PIPE_ALL>();  // #69
    }
    return;  // #71
}
