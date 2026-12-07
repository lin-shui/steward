#pragma once
#include "tensorutils_cce.h"
using namespace ascrip;

__aicore__ inline void robo_twin_batch_raster_tiles_linear_vec(GM_ADDR ranges_flat_, GM_ADDR geometry_, GM_ADDR span_meta_, GM_ADDR depth_bits_, GM_ADDR triangle_, int32_t tile_count, int32_t tiles_x, int32_t geometry_rows, int32_t span_rows, int32_t height, int32_t width, int32_t range_elements, int32_t pixel_pitch, int32_t views, GM_ADDR workspace)
{
    GMTensor<int32_t> ranges_flat((__gm__ int32_t*)ranges_flat_);
    GMTensor<float> geometry((__gm__ float*)geometry_);
    GMTensor<int32_t> span_meta((__gm__ int32_t*)span_meta_);
    GMTensor<int64_t> depth_bits((__gm__ int64_t*)depth_bits_);
    GMTensor<int32_t> triangle((__gm__ int32_t*)triangle_);
    SetAtomicNone();
    ResetMask();
    SetMaskNorm();
    const int32_t core = GetVecIdx();  // #1
    const int32_t view = ascrip::FloorMod<int32_t>(core, views);  // #2
    const int32_t idiv_1 = core / views;  // #1012
    const int32_t idiv_2 = core % views;  // #1013
    const int32_t vec_count = GetVecNum();  // #4
    const int32_t sub_1 = ((vec_count + views) - 1) - view;  // #5 #6 #7
    const int32_t idiv_9 = sub_1 / views;  // #1020
    const int32_t idiv_10 = sub_1 % views;  // #1021
    const bool idiv_11 = idiv_10 != 0;  // #1022
    const bool idiv_12 = sub_1 < 0;  // #1023
    const bool idiv_14 = idiv_12 != false;  // #1025
    const bool idiv_15 = idiv_11 && idiv_14;  // #1026
    const int32_t idiv_16 = (idiv_15) ? (1) : (0);  // #1027
    const int32_t workers = idiv_9 - idiv_16;  // #8
    const GMTensor<int64_t> view_2 = depth_bits[(view * pixel_pitch)];  // #11
    const GMTensor<int64_t> depth_bits_view = depth_bits[(view * pixel_pitch)];  // #12
    const GMTensor<int32_t> view_3 = triangle[(view * pixel_pitch)];  // #13
    const GMTensor<int32_t> triangle_view = triangle[(view * pixel_pitch)];  // #14
    const GMTensor<float> view_4 = geometry[(view * (geometry_rows * 8))];  // #15
    const GMTensor<int32_t> view_5 = span_meta[(view * (span_rows * 8))];  // #16
    const Tensor<float, Position::UB> geometry_ub((uint64_t)(0));  // #17
    const Tensor<int32_t, Position::UB> meta_ub((uint64_t)(1280));  // #18
    const Tensor<float, Position::UB> xs((uint64_t)(1792));  // #19
    const Tensor<int32_t, Position::UB> best((uint64_t)(1824));  // #20
    const Tensor<int32_t, Position::UB> best_id((uint64_t)(2112));  // #21
    const Tensor<uint32_t, Position::UB> depth_offsets((uint64_t)(2368));  // #22
    const Tensor<int64_t, Position::UB> depth64((uint64_t)(2880));  // #23
    const Tensor<float, Position::UB> ys((uint64_t)(3392));  // #24
    const Tensor<float, Position::UB> ax((uint64_t)(3424));  // #25
    const Tensor<float, Position::UB> ay((uint64_t)(3680));  // #26
    const Tensor<float, Position::UB> bx((uint64_t)(3936));  // #27
    const Tensor<float, Position::UB> by((uint64_t)(4192));  // #28
    const Tensor<float, Position::UB> cx((uint64_t)(4448));  // #29
    const Tensor<float, Position::UB> cy((uint64_t)(4704));  // #30
    const Tensor<float, Position::UB> scratch((uint64_t)(4960));  // #31
    const Tensor<float, Position::UB> w0((uint64_t)(5216));  // #32
    const Tensor<float, Position::UB> w1((uint64_t)(5472));  // #33
    const Tensor<float, Position::UB> w2((uint64_t)(5728));  // #34
    const Tensor<float, Position::UB> coverage((uint64_t)(5984));  // #35
    const Tensor<uint8_t, Position::UB> coverage_bits((uint64_t)(6240));  // #36
    const Tensor<float, Position::UB> ones((uint64_t)(6272));  // #37
    const Tensor<float, Position::UB> depth((uint64_t)(6528));  // #38
    SetMaskCount();  // #39
    SetVectorMask(64);  // #39
    vector_dup(ones.ptr(), (float)(1.0f), (uint8_t)(1), (uint16_t)1, 1, (uint8_t)8, 0);  // #39
    SetMaskNorm();  // #39
    ResetMask();  // #39
    const Tensor<uint8_t, Position::UB> masks((uint64_t)(6784));  // #40
    const Tensor<uint32_t, Position::UB> addr((uint64_t)(6912));  // #41
    const Tensor<int32_t, Position::UB> ids((uint64_t)(6944));  // #42
    const Tensor<int32_t, Position::UB> next_depth((uint64_t)(7200));  // #43
    const Tensor<int32_t, Position::UB> next_ids((uint64_t)(7456));  // #44
    for (int32_t word = 0; word < 128; word += 1) {  // #804
        const int32_t mod = word & 1;  // #45
        const bool cmp = mod != 0;  // #46
        int32_t choice_state = 0;  // #800
        if (cmp) {  // #51
            choice_state = 256;  // #801
        } else {
            choice_state = (word / 2) * 4;  // #47 #48 #802
        }
        const int32_t choice = (int32_t)(choice_state);  // #803
        depth_offsets.store(word, (uint32_t)((uint32_t)(choice)));  // #52 #54
    }
    best.store(64, (int32_t)(0));  // #59
    PipeBarrier<PIPE_ALL>();  // #60
    const int32_t mod_1 = width & 7;  // #61
    const bool cmp_1 = mod_1 == 0;  // #62
    int32_t tiles_per_work_state = 0;  // #805
    if (cmp_1) {  // #65
        tiles_per_work_state = 1;  // #806
    } else {
        tiles_per_work_state = tiles_x;  // #807
    }
    const int32_t tiles_per_work = (int32_t)(tiles_per_work_state);  // #808
    const int32_t idiv_17 = tile_count / tiles_per_work;  // #1028
    const int32_t idiv_18 = tile_count % tiles_per_work;  // #1029
    const bool idiv_19 = idiv_18 != 0;  // #1030
    const bool idiv_20 = tile_count < 0;  // #1031
    const bool idiv_21 = tiles_per_work < 0;  // #1032
    const bool idiv_22 = idiv_20 != idiv_21;  // #1033
    const bool idiv_23 = idiv_19 && idiv_22;  // #1034
    const int32_t idiv_24 = (idiv_23) ? (1) : (0);  // #1035
    const int32_t div_1 = idiv_17 - idiv_24;  // #66
    for (int32_t work = idiv_1; ((workers) > 0 ? work < div_1 : work > div_1); work += workers) {  // #1007
        for (int32_t local_tile = 0; local_tile < tiles_per_work; local_tile += 1) {  // #1006
            const int32_t tile = (work * tiles_per_work) + local_tile;  // #67 #68
            const int32_t tile_x = ascrip::FloorMod<int32_t>(tile, tiles_x) * 8;  // #69 #70
            const int32_t idiv_25 = tile / tiles_x;  // #1036
            const int32_t idiv_26 = tile % tiles_x;  // #1037
            const bool idiv_27 = idiv_26 != 0;  // #1038
            const bool idiv_28 = tile < 0;  // #1039
            const bool idiv_29 = tiles_x < 0;  // #1040
            const bool idiv_30 = idiv_28 != idiv_29;  // #1041
            const bool idiv_31 = idiv_27 && idiv_30;  // #1042
            const int32_t idiv_32 = (idiv_31) ? (1) : (0);  // #1043
            const int32_t div_2 = idiv_25 - idiv_32;  // #71
            const int32_t tile_y = div_2 * 8;  // #72
            xs.store(0, (float)((float)(tile_x) + 0.5f));  // #74 #75 #77
            xs.store(1, (float)((float)(tile_x + 1) + 0.5f));  // #78 #79 #80 #82
            xs.store(2, (float)((float)(tile_x + 2) + 0.5f));  // #83 #84 #85 #87
            xs.store(3, (float)((float)(tile_x + 3) + 0.5f));  // #88 #89 #90 #92
            xs.store(4, (float)((float)(tile_x + 4) + 0.5f));  // #93 #94 #95 #97
            xs.store(5, (float)((float)(tile_x + 5) + 0.5f));  // #98 #99 #100 #102
            xs.store(6, (float)((float)(tile_x + 6) + 0.5f));  // #103 #104 #105 #107
            xs.store(7, (float)((float)(tile_x + 7) + 0.5f));  // #108 #109 #110 #112
            const Tensor<int32_t, Position::UB> view_6 = best;  // #113
            PipeBarrier<PIPE_V>();  // c220: V-V hazard #114
            SetMaskCount();  // #114
            SetVectorMask(64);  // #114
            vector_dup(view_6.ptr(), (int32_t)(2139095040), (uint8_t)(1), (uint16_t)1, 1, (uint8_t)8, 0);  // #114
            SetMaskNorm();  // #114
            ResetMask();  // #114
            SetMaskCount();  // #115
            SetVectorMask(64);  // #115
            vector_dup(best_id.ptr(), (int32_t)(2147483647), (uint8_t)(1), (uint16_t)1, 1, (uint8_t)8, 0);  // #115
            SetMaskNorm();  // #115
            ResetMask();  // #115
            PipeBarrier<PIPE_ALL>();  // #116
            const int32_t begin = ranges_flat.load((view * range_elements) + (tile * 2));  // #118 #119 #120 #121
            const int32_t end = ranges_flat.load((view * range_elements) + ((tile * 2) + 1));  // #123 #124 #125 #126 #127
            for (int32_t packet = begin; packet < end; packet += 4) {  // #1001
                const int32_t count = Min(4, end - packet);  // #128 #129
                const int32_t g = packet * 10;  // #130
                const int32_t m = packet * 4;  // #131
                const Tensor<float, Position::UB> view_7 = geometry_ub;  // #133 #132
                const int32_t sub_3 = (g + (count * 10)) - g;  // #134 #135 #136
                const GMTensor<float> view_8 = geometry[((view * (geometry_rows * 8)) + (g * 8))];  // #137
                gm_to_ub_pad(view_7, view_8, sub_3, 32, 0, 0);  // #138
                const Tensor<int32_t, Position::UB> view_9 = meta_ub;  // #140 #139
                const int32_t sub_4 = (m + (count * 4)) - m;  // #141 #142 #143
                const GMTensor<int32_t> view_10 = span_meta[((view * (span_rows * 8)) + (m * 8))];  // #144
                gm_to_ub_pad(view_9, view_10, sub_4, 32, 0, 0);  // #145
                PipeBarrier<PIPE_ALL>();  // #146
                for (int32_t item = 0; item < count; item += 1) {  // #1000
                    const Tensor<float, Position::UB> geom = geometry_ub[((item * 10) * 8)];  // #147 #151
                    const int32_t mul_12 = item * 4;  // #152
                    const Tensor<int32_t, Position::UB> meta = meta_ub[(mul_12 * 8)];  // #156
                    const Tensor<int32_t, Position::UB> view_11 = meta_ub[(mul_12 * 8)];  // #158
                    PipeBarrier<PIPE_V>();  // c220: V-V hazard #159
                    SetMaskCount();  // #159
                    SetVectorMask(8);  // #159
                    vconv_s322f32a(ys.ptr(), view_11.ptr(), (uint8_t)(1), (uint16_t)0, (uint16_t)0, (uint16_t)8, (uint16_t)8);  // #159
                    SetMaskNorm();  // #159
                    ResetMask();  // #159
                    PipeBarrier<PIPE_V>();  // c220: V-V hazard #160 #161 #162
                    SetMaskCount();  // #162
                    SetVectorMask(8);  // #162
                    vadds(ys.ptr(), ys.ptr(), (float)((float)(tile_y) + 0.5f), (uint8_t)(1), (uint16_t)0, (uint16_t)0, (uint16_t)0, (uint16_t)0);  // #162
                    SetMaskNorm();  // #162
                    ResetMask();  // #162
                    const Tensor<float, Position::UB> view_12 = geometry_ub[((item * 10) * 8)];  // #163
                    ResetMask();  // #164
                    vbrcb((__ubuf__ uint32_t*)(ax.ptr()), (__ubuf__ uint32_t*)(view_12.ptr()), (uint16_t)1, (uint16_t)8, (uint8_t)(1));  // #164
                    const Tensor<float, Position::UB> view_13 = geometry_ub[(((item * 10) + 1) * 8)];  // #165
                    ResetMask();  // #166
                    vbrcb((__ubuf__ uint32_t*)(ay.ptr()), (__ubuf__ uint32_t*)(view_13.ptr()), (uint16_t)1, (uint16_t)8, (uint8_t)(1));  // #166
                    const Tensor<float, Position::UB> view_14 = geometry_ub[(((item * 10) + 2) * 8)];  // #167
                    ResetMask();  // #168
                    vbrcb((__ubuf__ uint32_t*)(bx.ptr()), (__ubuf__ uint32_t*)(view_14.ptr()), (uint16_t)1, (uint16_t)8, (uint8_t)(1));  // #168
                    const Tensor<float, Position::UB> view_15 = geometry_ub[(((item * 10) + 3) * 8)];  // #169
                    ResetMask();  // #170
                    vbrcb((__ubuf__ uint32_t*)(by.ptr()), (__ubuf__ uint32_t*)(view_15.ptr()), (uint16_t)1, (uint16_t)8, (uint8_t)(1));  // #170
                    const Tensor<float, Position::UB> view_16 = geometry_ub[(((item * 10) + 4) * 8)];  // #171
                    ResetMask();  // #172
                    vbrcb((__ubuf__ uint32_t*)(cx.ptr()), (__ubuf__ uint32_t*)(view_16.ptr()), (uint16_t)1, (uint16_t)8, (uint8_t)(1));  // #172
                    const Tensor<float, Position::UB> view_17 = geometry_ub[(((item * 10) + 5) * 8)];  // #173
                    ResetMask();  // #174
                    vbrcb((__ubuf__ uint32_t*)(cy.ptr()), (__ubuf__ uint32_t*)(view_17.ptr()), (uint16_t)1, (uint16_t)8, (uint8_t)(1));  // #174
                    PipeBarrier<PIPE_V>();  // c220: V-V hazard #175
                    vsub(ax.ptr(), ax.ptr(), xs.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #175
                    vsub(bx.ptr(), bx.ptr(), xs.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #176
                    vsub(cx.ptr(), cx.ptr(), xs.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #177
                    ResetMask();  // #178
                    vbrcb((__ubuf__ uint32_t*)(scratch.ptr()), (__ubuf__ uint32_t*)(ys.ptr()), (uint16_t)1, (uint16_t)8, (uint8_t)(1));  // #178
                    PipeBarrier<PIPE_V>();  // c220: V-V hazard #179
                    SetMaskCount();  // #179
                    SetVectorMask(64);  // #179
                    vsub(ay.ptr(), ay.ptr(), scratch.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #179
                    SetMaskNorm();  // #179
                    ResetMask();  // #179
                    SetMaskCount();  // #180
                    SetVectorMask(64);  // #180
                    vsub(by.ptr(), by.ptr(), scratch.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #180
                    SetMaskNorm();  // #180
                    ResetMask();  // #180
                    SetMaskCount();  // #181
                    SetVectorMask(64);  // #181
                    vsub(cy.ptr(), cy.ptr(), scratch.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #181
                    SetMaskNorm();  // #181
                    ResetMask();  // #181
                    PipeBarrier<PIPE_V>();  // c220: V-V hazard #182
                    SetMaskCount();  // #182
                    SetVectorMask(64);  // #182
                    vmul(w0.ptr(), bx.ptr(), cy.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #182
                    SetMaskNorm();  // #182
                    ResetMask();  // #182
                    SetMaskCount();  // #183
                    SetVectorMask(64);  // #183
                    vmul(scratch.ptr(), cx.ptr(), by.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #183
                    SetMaskNorm();  // #183
                    ResetMask();  // #183
                    PipeBarrier<PIPE_V>();  // c220: V-V hazard #184
                    SetMaskCount();  // #184
                    SetVectorMask(64);  // #184
                    vsub(w0.ptr(), w0.ptr(), scratch.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #184
                    SetMaskNorm();  // #184
                    ResetMask();  // #184
                    SetMaskCount();  // #185
                    SetVectorMask(64);  // #185
                    vmul(w1.ptr(), cx.ptr(), ay.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #185
                    SetMaskNorm();  // #185
                    ResetMask();  // #185
                    PipeBarrier<PIPE_V>();  // c220: V-V hazard #186
                    SetMaskCount();  // #186
                    SetVectorMask(64);  // #186
                    vmul(scratch.ptr(), ax.ptr(), cy.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #186
                    SetMaskNorm();  // #186
                    ResetMask();  // #186
                    PipeBarrier<PIPE_V>();  // c220: V-V hazard #187
                    SetMaskCount();  // #187
                    SetVectorMask(64);  // #187
                    vsub(w1.ptr(), w1.ptr(), scratch.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #187
                    SetMaskNorm();  // #187
                    ResetMask();  // #187
                    const Tensor<float, Position::UB> view_18 = geometry_ub[(((item * 10) + 9) * 8)];  // #188
                    PipeBarrier<PIPE_V>();  // c220: V-V hazard #189
                    ResetMask();  // #189
                    vbrcb((__ubuf__ uint32_t*)(scratch.ptr()), (__ubuf__ uint32_t*)(view_18.ptr()), (uint16_t)1, (uint16_t)8, (uint8_t)(1));  // #189
                    PipeBarrier<PIPE_V>();  // c220: V-V hazard #190
                    SetMaskCount();  // #190
                    SetVectorMask(64);  // #190
                    vmul(w0.ptr(), w0.ptr(), scratch.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #190
                    SetMaskNorm();  // #190
                    ResetMask();  // #190
                    SetMaskCount();  // #191
                    SetVectorMask(64);  // #191
                    vmul(w1.ptr(), w1.ptr(), scratch.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #191
                    SetMaskNorm();  // #191
                    ResetMask();  // #191
                    PipeBarrier<PIPE_V>();  // c220: V-V hazard #192
                    SetMaskCount();  // #192
                    SetVectorMask(64);  // #192
                    vsub(w2.ptr(), ones.ptr(), w0.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #192
                    SetMaskNorm();  // #192
                    ResetMask();  // #192
                    PipeBarrier<PIPE_V>();  // c220: V-V hazard #193
                    SetMaskCount();  // #193
                    SetVectorMask(64);  // #193
                    vsub(w2.ptr(), w2.ptr(), w1.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #193
                    SetMaskNorm();  // #193
                    ResetMask();  // #193
                    SetMaskCount();  // #194
                    SetVectorMask(64);  // #194
                    vmin(coverage.ptr(), w0.ptr(), w1.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #194
                    SetMaskNorm();  // #194
                    ResetMask();  // #194
                    PipeBarrier<PIPE_V>();  // c220: V-V hazard #195
                    SetMaskCount();  // #195
                    SetVectorMask(64);  // #195
                    vmin(coverage.ptr(), coverage.ptr(), w2.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #195
                    SetMaskNorm();  // #195
                    ResetMask();  // #195
                    PipeBarrier<PIPE_V>();  // c220: V-V hazard #196
                    vcmpvs_ge((__ubuf__ uint8_t*)(coverage_bits.ptr()), coverage.ptr(), (float)(0.0f), (uint8_t)(1), (uint16_t)0, (uint16_t)1, (uint16_t)0, (uint16_t)0);  // #196
                    const Tensor<float, Position::UB> view_19 = geometry_ub[(((item * 10) + 6) * 8)];  // #197
                    ResetMask();  // #198
                    vbrcb((__ubuf__ uint32_t*)(scratch.ptr()), (__ubuf__ uint32_t*)(view_19.ptr()), (uint16_t)1, (uint16_t)8, (uint8_t)(1));  // #198
                    PipeBarrier<PIPE_V>();  // c220: V-V hazard #199
                    SetMaskCount();  // #199
                    SetVectorMask(64);  // #199
                    vdiv(scratch.ptr(), ones.ptr(), scratch.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #199
                    SetMaskNorm();  // #199
                    ResetMask();  // #199
                    PipeBarrier<PIPE_V>();  // c220: V-V hazard #200
                    SetMaskCount();  // #200
                    SetVectorMask(64);  // #200
                    vmul(w0.ptr(), w0.ptr(), scratch.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #200
                    SetMaskNorm();  // #200
                    ResetMask();  // #200
                    const Tensor<float, Position::UB> view_20 = geometry_ub[(((item * 10) + 7) * 8)];  // #201
                    PipeBarrier<PIPE_V>();  // c220: V-V hazard #202
                    ResetMask();  // #202
                    vbrcb((__ubuf__ uint32_t*)(scratch.ptr()), (__ubuf__ uint32_t*)(view_20.ptr()), (uint16_t)1, (uint16_t)8, (uint8_t)(1));  // #202
                    PipeBarrier<PIPE_V>();  // c220: V-V hazard #203
                    SetMaskCount();  // #203
                    SetVectorMask(64);  // #203
                    vdiv(scratch.ptr(), ones.ptr(), scratch.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #203
                    SetMaskNorm();  // #203
                    ResetMask();  // #203
                    PipeBarrier<PIPE_V>();  // c220: V-V hazard #204
                    SetMaskCount();  // #204
                    SetVectorMask(64);  // #204
                    vmul(w1.ptr(), w1.ptr(), scratch.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #204
                    SetMaskNorm();  // #204
                    ResetMask();  // #204
                    const Tensor<float, Position::UB> view_21 = geometry_ub[(((item * 10) + 8) * 8)];  // #205
                    PipeBarrier<PIPE_V>();  // c220: V-V hazard #206
                    ResetMask();  // #206
                    vbrcb((__ubuf__ uint32_t*)(scratch.ptr()), (__ubuf__ uint32_t*)(view_21.ptr()), (uint16_t)1, (uint16_t)8, (uint8_t)(1));  // #206
                    PipeBarrier<PIPE_V>();  // c220: V-V hazard #207
                    SetMaskCount();  // #207
                    SetVectorMask(64);  // #207
                    vdiv(scratch.ptr(), ones.ptr(), scratch.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #207
                    SetMaskNorm();  // #207
                    ResetMask();  // #207
                    PipeBarrier<PIPE_V>();  // c220: V-V hazard #208
                    SetMaskCount();  // #208
                    SetVectorMask(64);  // #208
                    vmul(w2.ptr(), w2.ptr(), scratch.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #208
                    SetMaskNorm();  // #208
                    ResetMask();  // #208
                    SetMaskCount();  // #209
                    SetVectorMask(64);  // #209
                    vadd(w0.ptr(), w0.ptr(), w1.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #209
                    SetMaskNorm();  // #209
                    ResetMask();  // #209
                    PipeBarrier<PIPE_V>();  // c220: V-V hazard #210
                    SetMaskCount();  // #210
                    SetVectorMask(64);  // #210
                    vadd(w0.ptr(), w0.ptr(), w2.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #210
                    SetMaskNorm();  // #210
                    ResetMask();  // #210
                    PipeBarrier<PIPE_V>();  // c220: V-V hazard #211
                    SetMaskCount();  // #211
                    SetVectorMask(64);  // #211
                    vdiv(depth.ptr(), ones.ptr(), w0.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #211
                    SetMaskNorm();  // #211
                    ResetMask();  // #211
                    const Tensor<int32_t, Position::UB> view_22 = depth.as<int32_t>();  // #213
                    const Tensor<int32_t, Position::UB> view_23 = best;  // #214
                    PipeBarrier<PIPE_ALL>();  // #215
                    const Tensor<uint64_t, Position::UB> pairs = meta_ub.as<uint64_t>()[(mul_12 * 4)];  // #216
                    const Tensor<uint64_t, Position::UB> point_12 = meta_ub.as<uint64_t>()[(mul_12 * 4)];  // #217
                    const bool aligned = point_12.load(0) == 4294967296ULL;  // #218 #220
                    bool aligned_1_state = false;  // #809
                    if (aligned) {  // #227
                        const Tensor<uint64_t, Position::UB> point_13 = meta_ub.as<uint64_t>()[((mul_12 * 4) + 1)];  // #221
                        aligned_1_state = point_13.load(0) == 12884901890ULL;  // #222 #224 #810
                    } else {
                        aligned_1_state = aligned;  // #811
                    }
                    const bool aligned_1 = (bool)(aligned_1_state);  // #812
                    bool aligned_2_state = false;  // #813
                    if (aligned_1) {  // #234
                        const Tensor<uint64_t, Position::UB> point_14 = meta_ub.as<uint64_t>()[((mul_12 * 4) + 2)];  // #228
                        aligned_2_state = point_14.load(0) == 21474836484ULL;  // #229 #231 #814
                    } else {
                        aligned_2_state = aligned_1;  // #815
                    }
                    const bool aligned_2 = (bool)(aligned_2_state);  // #816
                    bool aligned_3_state = false;  // #817
                    if (aligned_2) {  // #241
                        const Tensor<uint64_t, Position::UB> point_15 = meta_ub.as<uint64_t>()[((mul_12 * 4) + 3)];  // #235
                        aligned_3_state = point_15.load(0) == 30064771078ULL;  // #236 #238 #818
                    } else {
                        aligned_3_state = aligned_2;  // #819
                    }
                    const bool aligned_3 = (bool)(aligned_3_state);  // #820
                    if (aligned_3) {  // #762
                        const Tensor<uint64_t, Position::UB> point_16 = meta_ub.as<uint64_t>()[((mul_12 + 1) * 4)];  // #242
                        const bool cmp_5 = point_16.load(0) == 0ULL;  // #243 #244
                        bool full_state = false;  // #821
                        if (cmp_5) {  // #251
                            const Tensor<uint64_t, Position::UB> point_17 = meta_ub.as<uint64_t>()[((mul_12 + 2) * 4)];  // #245
                            full_state = point_17.load(0) == 34359738376ULL;  // #246 #248 #822
                        } else {
                            full_state = cmp_5;  // #823
                        }
                        const bool full = (bool)(full_state);  // #824
                        bool full_1_state = false;  // #825
                        if (full) {  // #264
                            const Tensor<uint64_t, Position::UB> point_18 = meta_ub.as<uint64_t>()[(((mul_12 + 1) * 4) + 1)];  // #252
                            const bool cmp_7 = point_18.load(0) == 0ULL;  // #253 #254
                            bool choice_1_state = false;  // #826
                            if (cmp_7) {  // #261
                                const Tensor<uint64_t, Position::UB> point_19 = meta_ub.as<uint64_t>()[(((mul_12 + 2) * 4) + 1)];  // #255
                                choice_1_state = point_19.load(0) == 34359738376ULL;  // #256 #258 #827
                            } else {
                                choice_1_state = cmp_7;  // #828
                            }
                            full_1_state = (bool)(choice_1_state);  // #829 #830
                        } else {
                            full_1_state = full;  // #831
                        }
                        const bool full_1 = (bool)(full_1_state);  // #832
                        bool full_2_state = false;  // #833
                        if (full_1) {  // #277
                            const Tensor<uint64_t, Position::UB> point_20 = meta_ub.as<uint64_t>()[(((mul_12 + 1) * 4) + 2)];  // #265
                            const bool cmp_9 = point_20.load(0) == 0ULL;  // #266 #267
                            bool choice_2_state = false;  // #834
                            if (cmp_9) {  // #274
                                const Tensor<uint64_t, Position::UB> point_21 = meta_ub.as<uint64_t>()[(((mul_12 + 2) * 4) + 2)];  // #268
                                choice_2_state = point_21.load(0) == 34359738376ULL;  // #269 #271 #835
                            } else {
                                choice_2_state = cmp_9;  // #836
                            }
                            full_2_state = (bool)(choice_2_state);  // #837 #838
                        } else {
                            full_2_state = full_1;  // #839
                        }
                        const bool full_2 = (bool)(full_2_state);  // #840
                        bool full_3_state = false;  // #841
                        if (full_2) {  // #290
                            const Tensor<uint64_t, Position::UB> point_22 = meta_ub.as<uint64_t>()[(((mul_12 + 1) * 4) + 3)];  // #278
                            const bool cmp_11 = point_22.load(0) == 0ULL;  // #279 #280
                            bool choice_3_state = false;  // #842
                            if (cmp_11) {  // #287
                                const Tensor<uint64_t, Position::UB> point_23 = meta_ub.as<uint64_t>()[(((mul_12 + 2) * 4) + 3)];  // #281
                                choice_3_state = point_23.load(0) == 34359738376ULL;  // #282 #284 #843
                            } else {
                                choice_3_state = cmp_11;  // #844
                            }
                            full_3_state = (bool)(choice_3_state);  // #845 #846
                        } else {
                            full_3_state = full_2;  // #847
                        }
                        const bool full_3 = (bool)(full_3_state);  // #848
                        const uint64_t spans = ~(0);  // #292
                        const bool not_ = !(full_3);  // #293
                        uint64_t spans_4_state = 0ULL;  // #849
                        if (not_) {  // #317
                            uint64_t spans_3_state = 0ULL;  // #850
                            for (int32_t row = 0; row < 8; row += 1) {  // #853
                                const uint64_t spans_carry = (uint64_t)(spans_3_state);  // #851
                                const int32_t lo = meta_ub.load(((mul_12 + 1) * 8) + row);  // #296 #297 #298 #299
                                const int32_t hi = meta_ub.load(((mul_12 + 2) * 8) + row);  // #301 #302 #303 #304
                                const int32_t row_bits = (255 << lo) & ((1 << hi) - 1);  // #305 #306 #307 #308
                                spans_3_state = spans_carry | ((uint64_t)(row_bits) << (row * 8));  // #309 #310 #311 #312 #852
                            }
                            spans_4_state = (uint64_t)(spans_3_state);  // #854 #855
                        } else {
                            spans_4_state = spans;  // #856
                        }
                        const uint64_t spans_4 = (uint64_t)(spans_4_state);  // #857
                        const Tensor<uint64_t, Position::UB> view_24 = coverage_bits.as<uint64_t>();  // #318
                        const Tensor<uint64_t, Position::UB> point_26 = coverage_bits.as<uint64_t>();  // #319
                        const uint64_t live = spans_4 & point_26.load(0);  // #320 #321
                        if (live != 0ULL) {  // #322 #521
                            const Tensor<float, Position::UB> view_25 = ids.as<float>();  // #323
                            const Tensor<int32_t, Position::UB> view_26 = meta_ub[((mul_12 + 3) * 8)];  // #324
                            const Tensor<float, Position::UB> view_27 = meta_ub.as<float>()[((mul_12 + 3) * 8)];  // #325
                            ResetMask();  // #326
                            vbrcb((__ubuf__ uint32_t*)(view_25.ptr()), (__ubuf__ uint32_t*)(view_27.ptr()), (uint16_t)1, (uint16_t)8, (uint8_t)(1));  // #326
                            PipeBarrier<PIPE_V>();  // #327
                            const Tensor<uint8_t, Position::UB> view_28 = masks;  // #328
                            const Tensor<float, Position::UB> view_29 = depth;  // #329
                            const Tensor<float, Position::UB> view_30 = best.as<float>();  // #330
                            vcmpv_lt((__ubuf__ uint8_t*)(view_28.ptr()), view_29.ptr(), view_30.ptr(), (uint8_t)(1), (uint8_t)0, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #331
                            const Tensor<uint8_t, Position::UB> view_31 = masks[32];  // #332
                            PipeBarrier<PIPE_V>();  // c220: V-V hazard #333
                            vcmpv_eq((__ubuf__ uint8_t*)(view_31.ptr()), view_22.ptr(), view_23.ptr(), (uint8_t)(1), (uint8_t)0, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #333
                            const Tensor<uint8_t, Position::UB> view_32 = masks[64];  // #334
                            PipeBarrier<PIPE_V>();  // c220: V-V hazard #335
                            vcmpv_eq((__ubuf__ uint8_t*)(view_32.ptr()), ids.ptr(), best_id.ptr(), (uint8_t)(1), (uint8_t)0, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #335
                            PipeBarrier<PIPE_ALL>();  // #336
                            const Tensor<uint64_t, Position::UB> words = masks.as<uint64_t>();  // #337
                            const Tensor<uint64_t, Position::UB> point_27 = masks.as<uint64_t>();  // #338
                            const uint64_t wins = live & point_27.load(0);  // #339 #340
                            const Tensor<uint64_t, Position::UB> point_28 = masks.as<uint64_t>()[4];  // #341
                            const Tensor<uint64_t, Position::UB> point_29 = masks.as<uint64_t>()[8];  // #344
                            const uint64_t ties = (live & point_28.load(0)) & ~(point_29.load(0));  // #342 #343 #345 #346 #347
                            const bool cmp_14 = ties != 0ULL;  // #348
                            uint64_t wins_27_state = 0ULL;  // #858
                            if (cmp_14) {  // #502
                                uint64_t wins_26_state = wins;  // #859
                                for (int32_t row_1 = 0; row_1 < 8; row_1 += 1) {  // #930
                                    const uint64_t wins_carry = (uint64_t)(wins_26_state);  // #860
                                    const uint64_t row_ties = (ties >> (row_1 * 8)) & 255ULL;  // #349 #350 #352
                                    const bool cmp_15 = row_ties != 0ULL;  // #353
                                    uint64_t wins_25_state = 0ULL;  // #861
                                    if (cmp_15) {  // #497
                                        const int32_t tid = meta_ub.load(((mul_12 + 3) * 8) + row_1);  // #355 #356 #357 #358
                                        const int32_t mul_19 = row_1 * 8;  // #359
                                        const bool cmp_16 = (row_ties & 1ULL) != 0ULL;  // #362 #363
                                        uint64_t wins_3_state = 0ULL;  // #862
                                        if (cmp_16) {  // #375
                                            const bool cmp_17 = tid < best_id.load(mul_19);  // #365 #366
                                            uint64_t wins_2_state = 0ULL;  // #863
                                            if (cmp_17) {  // #372
                                                wins_2_state = wins_carry | (1ULL << mul_19);  // #368 #369 #864
                                            } else {
                                                wins_2_state = wins_carry;  // #865
                                            }
                                            wins_3_state = (uint64_t)(wins_2_state);  // #866 #867
                                        } else {
                                            wins_3_state = wins_carry;  // #868
                                        }
                                        const uint64_t wins_3 = (uint64_t)(wins_3_state);  // #869
                                        const int32_t col_1 = (row_1 * 8) + 1;  // #376 #377
                                        const bool cmp_18 = (row_ties & 2ULL) != 0ULL;  // #379 #380
                                        uint64_t wins_6_state = 0ULL;  // #870
                                        if (cmp_18) {  // #392
                                            const bool cmp_19 = tid < best_id.load(col_1);  // #382 #383
                                            uint64_t wins_5_state = 0ULL;  // #871
                                            if (cmp_19) {  // #389
                                                wins_5_state = wins_3 | (1ULL << col_1);  // #385 #386 #872
                                            } else {
                                                wins_5_state = wins_3;  // #873
                                            }
                                            wins_6_state = (uint64_t)(wins_5_state);  // #874 #875
                                        } else {
                                            wins_6_state = wins_3;  // #876
                                        }
                                        const uint64_t wins_6 = (uint64_t)(wins_6_state);  // #877
                                        const int32_t col_2 = (row_1 * 8) + 2;  // #393 #394
                                        const bool cmp_20 = (row_ties & 4ULL) != 0ULL;  // #396 #397
                                        uint64_t wins_9_state = 0ULL;  // #878
                                        if (cmp_20) {  // #409
                                            const bool cmp_21 = tid < best_id.load(col_2);  // #399 #400
                                            uint64_t wins_8_state = 0ULL;  // #879
                                            if (cmp_21) {  // #406
                                                wins_8_state = wins_6 | (1ULL << col_2);  // #402 #403 #880
                                            } else {
                                                wins_8_state = wins_6;  // #881
                                            }
                                            wins_9_state = (uint64_t)(wins_8_state);  // #882 #883
                                        } else {
                                            wins_9_state = wins_6;  // #884
                                        }
                                        const uint64_t wins_9 = (uint64_t)(wins_9_state);  // #885
                                        const int32_t col_3 = (row_1 * 8) + 3;  // #410 #411
                                        const bool cmp_22 = (row_ties & 8ULL) != 0ULL;  // #413 #414
                                        uint64_t wins_12_state = 0ULL;  // #886
                                        if (cmp_22) {  // #426
                                            const bool cmp_23 = tid < best_id.load(col_3);  // #416 #417
                                            uint64_t wins_11_state = 0ULL;  // #887
                                            if (cmp_23) {  // #423
                                                wins_11_state = wins_9 | (1ULL << col_3);  // #419 #420 #888
                                            } else {
                                                wins_11_state = wins_9;  // #889
                                            }
                                            wins_12_state = (uint64_t)(wins_11_state);  // #890 #891
                                        } else {
                                            wins_12_state = wins_9;  // #892
                                        }
                                        const uint64_t wins_12 = (uint64_t)(wins_12_state);  // #893
                                        const int32_t col_4 = (row_1 * 8) + 4;  // #427 #428
                                        const bool cmp_24 = (row_ties & 16ULL) != 0ULL;  // #430 #431
                                        uint64_t wins_15_state = 0ULL;  // #894
                                        if (cmp_24) {  // #443
                                            const bool cmp_25 = tid < best_id.load(col_4);  // #433 #434
                                            uint64_t wins_14_state = 0ULL;  // #895
                                            if (cmp_25) {  // #440
                                                wins_14_state = wins_12 | (1ULL << col_4);  // #436 #437 #896
                                            } else {
                                                wins_14_state = wins_12;  // #897
                                            }
                                            wins_15_state = (uint64_t)(wins_14_state);  // #898 #899
                                        } else {
                                            wins_15_state = wins_12;  // #900
                                        }
                                        const uint64_t wins_15 = (uint64_t)(wins_15_state);  // #901
                                        const int32_t col_5 = (row_1 * 8) + 5;  // #444 #445
                                        const bool cmp_26 = (row_ties & 32ULL) != 0ULL;  // #447 #448
                                        uint64_t wins_18_state = 0ULL;  // #902
                                        if (cmp_26) {  // #460
                                            const bool cmp_27 = tid < best_id.load(col_5);  // #450 #451
                                            uint64_t wins_17_state = 0ULL;  // #903
                                            if (cmp_27) {  // #457
                                                wins_17_state = wins_15 | (1ULL << col_5);  // #453 #454 #904
                                            } else {
                                                wins_17_state = wins_15;  // #905
                                            }
                                            wins_18_state = (uint64_t)(wins_17_state);  // #906 #907
                                        } else {
                                            wins_18_state = wins_15;  // #908
                                        }
                                        const uint64_t wins_18 = (uint64_t)(wins_18_state);  // #909
                                        const int32_t col_6 = (row_1 * 8) + 6;  // #461 #462
                                        const bool cmp_28 = (row_ties & 64ULL) != 0ULL;  // #464 #465
                                        uint64_t wins_21_state = 0ULL;  // #910
                                        if (cmp_28) {  // #477
                                            const bool cmp_29 = tid < best_id.load(col_6);  // #467 #468
                                            uint64_t wins_20_state = 0ULL;  // #911
                                            if (cmp_29) {  // #474
                                                wins_20_state = wins_18 | (1ULL << col_6);  // #470 #471 #912
                                            } else {
                                                wins_20_state = wins_18;  // #913
                                            }
                                            wins_21_state = (uint64_t)(wins_20_state);  // #914 #915
                                        } else {
                                            wins_21_state = wins_18;  // #916
                                        }
                                        const uint64_t wins_21 = (uint64_t)(wins_21_state);  // #917
                                        const int32_t col_7 = (row_1 * 8) + 7;  // #478 #479
                                        const bool cmp_30 = (row_ties & 128ULL) != 0ULL;  // #481 #482
                                        uint64_t wins_24_state = 0ULL;  // #918
                                        if (cmp_30) {  // #494
                                            const bool cmp_31 = tid < best_id.load(col_7);  // #484 #485
                                            uint64_t wins_23_state = 0ULL;  // #919
                                            if (cmp_31) {  // #491
                                                wins_23_state = wins_21 | (1ULL << col_7);  // #487 #488 #920
                                            } else {
                                                wins_23_state = wins_21;  // #921
                                            }
                                            wins_24_state = (uint64_t)(wins_23_state);  // #922 #923
                                        } else {
                                            wins_24_state = wins_21;  // #924
                                        }
                                        wins_25_state = (uint64_t)(wins_24_state);  // #925 #926
                                    } else {
                                        wins_25_state = wins_carry;  // #927
                                    }
                                    wins_26_state = (uint64_t)(wins_25_state);  // #928 #929
                                }
                                wins_27_state = (uint64_t)(wins_26_state);  // #931 #932
                            } else {
                                wins_27_state = wins;  // #933
                            }
                            const uint64_t wins_27 = (uint64_t)(wins_27_state);  // #934
                            if (wins_27 != 0ULL) {  // #503 #520
                                const Tensor<uint64_t, Position::UB> point_39 = masks.as<uint64_t>()[12];  // #504
                                point_39.store(0, (uint64_t)(wins_27));  // #505
                                PipeBarrier<PIPE_ALL>();  // #506
                                const Tensor<float, Position::UB> view_33 = next_depth.as<float>();  // #507
                                const Tensor<uint8_t, Position::UB> view_34 = masks[96];  // #508
                                const Tensor<float, Position::UB> view_35 = depth;  // #509
                                const Tensor<float, Position::UB> view_36 = best.as<float>();  // #510
                                SetMaskCount();  // #511
                                SetVectorMask(8);  // #511
                                vector_dup((__ubuf__ uint32_t*)(addr.ptr()), (uint32_t)(uint64_t)(view_34.ptr()), (uint8_t)1, (uint16_t)1, 1, (uint8_t)8, 0);  // #511
                                SetMaskNorm();  // #511
                                ResetMask();  // #511
                                pipe_barrier(PIPE_V);  // #511
                                set_cmpmask(addr.ptr());  // #511
                                pipe_barrier(PIPE_V);  // #511
                                vsel(view_33.ptr(), view_35.ptr(), view_36.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0, (uint8_t)2);  // #511
                                const Tensor<float, Position::UB> view_37 = next_ids.as<float>();  // #512
                                const Tensor<uint8_t, Position::UB> view_38 = masks[96];  // #513
                                const Tensor<float, Position::UB> view_39 = ids.as<float>();  // #514
                                const Tensor<float, Position::UB> view_40 = best_id.as<float>();  // #515
                                PipeBarrier<PIPE_V>();  // c220: V-V hazard #516
                                SetMaskCount();  // #516
                                SetVectorMask(8);  // #516
                                vector_dup((__ubuf__ uint32_t*)(addr.ptr()), (uint32_t)(uint64_t)(view_38.ptr()), (uint8_t)1, (uint16_t)1, 1, (uint8_t)8, 0);  // #516
                                SetMaskNorm();  // #516
                                ResetMask();  // #516
                                pipe_barrier(PIPE_V);  // #516
                                set_cmpmask(addr.ptr());  // #516
                                pipe_barrier(PIPE_V);  // #516
                                vsel(view_37.ptr(), view_39.ptr(), view_40.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0, (uint8_t)2);  // #516
                                PipeBarrier<PIPE_ALL>();  // #517
                                ub_to_ub(view_23, next_depth, 1, 8, 0, 1);  // #518
                                ub_to_ub(best_id, next_ids, 1, 8, 0, 0);  // #519
                            }
                        }
                    } else {
                        for (int32_t span = 0; span < 8; span += 1) {  // #999
                            const int32_t x0 = meta_ub.load(((mul_12 + 1) * 8) + span);  // #523 #524 #525 #526
                            const int32_t x1 = meta_ub.load(((mul_12 + 2) * 8) + span);  // #528 #529 #530 #531
                            const int32_t hits = ((int32_t)(coverage_bits.load(span)) & (255 << x0)) & ((1 << x1) - 1);  // #533 #534 #535 #536 #537 #538 #539
                            if (hits != 0) {  // #540 #759
                                const int32_t row_2 = meta_ub.load((mul_12 * 8) + span) * 8;  // #542 #543 #544 #545
                                const int32_t tid_1 = meta_ub.load(((mul_12 + 3) * 8) + span);  // #547 #548 #549 #550
                                if ((hits & 1) != 0) {  // #551 #552 #576
                                    const int32_t mul_31 = span * 8;  // #554
                                    const Tensor<int32_t, Position::UB> point_45 = depth.as<int32_t>()[mul_31];  // #556
                                    const int32_t z = point_45.load(0);  // #557
                                    const int32_t depth_1 = best.load(row_2);  // #559
                                    const bool cmp_35 = z < depth_1;  // #560
                                    bool choice_5_state = false;  // #935
                                    if (cmp_35) {  // #570
                                        choice_5_state = true;  // #936
                                    } else {
                                        const bool cmp_36 = z == depth_1;  // #561
                                        bool choice_4_state = false;  // #937
                                        if (cmp_36) {  // #567
                                            choice_4_state = tid_1 < best_id.load(row_2);  // #563 #564 #938
                                        } else {
                                            choice_4_state = false;  // #939
                                        }
                                        choice_5_state = (bool)(choice_4_state);  // #940 #941
                                    }
                                    const bool choice_5 = (bool)(choice_5_state);  // #942
                                    if (choice_5) {  // #575
                                        best.store(row_2, (int32_t)(z));  // #572
                                        best_id.store(row_2, (int32_t)(tid_1));  // #574
                                    }
                                }
                                if ((hits & 2) != 0) {  // #577 #578 #602
                                    const int32_t pixel_1 = row_2 + 1;  // #579
                                    const int32_t add_39 = (span * 8) + 1;  // #580 #581
                                    const Tensor<int32_t, Position::UB> point_50 = depth.as<int32_t>()[add_39];  // #582
                                    const int32_t z_1 = point_50.load(0);  // #583
                                    const int32_t depth_2 = best.load(pixel_1);  // #585
                                    const bool cmp_39 = z_1 < depth_2;  // #586
                                    bool choice_7_state = false;  // #943
                                    if (cmp_39) {  // #596
                                        choice_7_state = true;  // #944
                                    } else {
                                        const bool cmp_40 = z_1 == depth_2;  // #587
                                        bool choice_6_state = false;  // #945
                                        if (cmp_40) {  // #593
                                            choice_6_state = tid_1 < best_id.load(pixel_1);  // #589 #590 #946
                                        } else {
                                            choice_6_state = false;  // #947
                                        }
                                        choice_7_state = (bool)(choice_6_state);  // #948 #949
                                    }
                                    const bool choice_7 = (bool)(choice_7_state);  // #950
                                    if (choice_7) {  // #601
                                        best.store(pixel_1, (int32_t)(z_1));  // #598
                                        best_id.store(pixel_1, (int32_t)(tid_1));  // #600
                                    }
                                }
                                if ((hits & 4) != 0) {  // #603 #604 #628
                                    const int32_t pixel_2 = row_2 + 2;  // #605
                                    const int32_t add_40 = (span * 8) + 2;  // #606 #607
                                    const Tensor<int32_t, Position::UB> point_55 = depth.as<int32_t>()[add_40];  // #608
                                    const int32_t z_2 = point_55.load(0);  // #609
                                    const int32_t depth_3 = best.load(pixel_2);  // #611
                                    const bool cmp_43 = z_2 < depth_3;  // #612
                                    bool choice_9_state = false;  // #951
                                    if (cmp_43) {  // #622
                                        choice_9_state = true;  // #952
                                    } else {
                                        const bool cmp_44 = z_2 == depth_3;  // #613
                                        bool choice_8_state = false;  // #953
                                        if (cmp_44) {  // #619
                                            choice_8_state = tid_1 < best_id.load(pixel_2);  // #615 #616 #954
                                        } else {
                                            choice_8_state = false;  // #955
                                        }
                                        choice_9_state = (bool)(choice_8_state);  // #956 #957
                                    }
                                    const bool choice_9 = (bool)(choice_9_state);  // #958
                                    if (choice_9) {  // #627
                                        best.store(pixel_2, (int32_t)(z_2));  // #624
                                        best_id.store(pixel_2, (int32_t)(tid_1));  // #626
                                    }
                                }
                                if ((hits & 8) != 0) {  // #629 #630 #654
                                    const int32_t pixel_3 = row_2 + 3;  // #631
                                    const int32_t add_41 = (span * 8) + 3;  // #632 #633
                                    const Tensor<int32_t, Position::UB> point_60 = depth.as<int32_t>()[add_41];  // #634
                                    const int32_t z_3 = point_60.load(0);  // #635
                                    const int32_t depth_4 = best.load(pixel_3);  // #637
                                    const bool cmp_47 = z_3 < depth_4;  // #638
                                    bool choice_11_state = false;  // #959
                                    if (cmp_47) {  // #648
                                        choice_11_state = true;  // #960
                                    } else {
                                        const bool cmp_48 = z_3 == depth_4;  // #639
                                        bool choice_10_state = false;  // #961
                                        if (cmp_48) {  // #645
                                            choice_10_state = tid_1 < best_id.load(pixel_3);  // #641 #642 #962
                                        } else {
                                            choice_10_state = false;  // #963
                                        }
                                        choice_11_state = (bool)(choice_10_state);  // #964 #965
                                    }
                                    const bool choice_11 = (bool)(choice_11_state);  // #966
                                    if (choice_11) {  // #653
                                        best.store(pixel_3, (int32_t)(z_3));  // #650
                                        best_id.store(pixel_3, (int32_t)(tid_1));  // #652
                                    }
                                }
                                if ((hits & 16) != 0) {  // #655 #656 #680
                                    const int32_t pixel_4 = row_2 + 4;  // #657
                                    const int32_t add_42 = (span * 8) + 4;  // #658 #659
                                    const Tensor<int32_t, Position::UB> point_65 = depth.as<int32_t>()[add_42];  // #660
                                    const int32_t z_4 = point_65.load(0);  // #661
                                    const int32_t depth_5 = best.load(pixel_4);  // #663
                                    const bool cmp_51 = z_4 < depth_5;  // #664
                                    bool choice_13_state = false;  // #967
                                    if (cmp_51) {  // #674
                                        choice_13_state = true;  // #968
                                    } else {
                                        const bool cmp_52 = z_4 == depth_5;  // #665
                                        bool choice_12_state = false;  // #969
                                        if (cmp_52) {  // #671
                                            choice_12_state = tid_1 < best_id.load(pixel_4);  // #667 #668 #970
                                        } else {
                                            choice_12_state = false;  // #971
                                        }
                                        choice_13_state = (bool)(choice_12_state);  // #972 #973
                                    }
                                    const bool choice_13 = (bool)(choice_13_state);  // #974
                                    if (choice_13) {  // #679
                                        best.store(pixel_4, (int32_t)(z_4));  // #676
                                        best_id.store(pixel_4, (int32_t)(tid_1));  // #678
                                    }
                                }
                                if ((hits & 32) != 0) {  // #681 #682 #706
                                    const int32_t pixel_5 = row_2 + 5;  // #683
                                    const int32_t add_43 = (span * 8) + 5;  // #684 #685
                                    const Tensor<int32_t, Position::UB> point_70 = depth.as<int32_t>()[add_43];  // #686
                                    const int32_t z_5 = point_70.load(0);  // #687
                                    const int32_t depth_6 = best.load(pixel_5);  // #689
                                    const bool cmp_55 = z_5 < depth_6;  // #690
                                    bool choice_15_state = false;  // #975
                                    if (cmp_55) {  // #700
                                        choice_15_state = true;  // #976
                                    } else {
                                        const bool cmp_56 = z_5 == depth_6;  // #691
                                        bool choice_14_state = false;  // #977
                                        if (cmp_56) {  // #697
                                            choice_14_state = tid_1 < best_id.load(pixel_5);  // #693 #694 #978
                                        } else {
                                            choice_14_state = false;  // #979
                                        }
                                        choice_15_state = (bool)(choice_14_state);  // #980 #981
                                    }
                                    const bool choice_15 = (bool)(choice_15_state);  // #982
                                    if (choice_15) {  // #705
                                        best.store(pixel_5, (int32_t)(z_5));  // #702
                                        best_id.store(pixel_5, (int32_t)(tid_1));  // #704
                                    }
                                }
                                if ((hits & 64) != 0) {  // #707 #708 #732
                                    const int32_t pixel_6 = row_2 + 6;  // #709
                                    const int32_t add_44 = (span * 8) + 6;  // #710 #711
                                    const Tensor<int32_t, Position::UB> point_75 = depth.as<int32_t>()[add_44];  // #712
                                    const int32_t z_6 = point_75.load(0);  // #713
                                    const int32_t depth_7 = best.load(pixel_6);  // #715
                                    const bool cmp_59 = z_6 < depth_7;  // #716
                                    bool choice_17_state = false;  // #983
                                    if (cmp_59) {  // #726
                                        choice_17_state = true;  // #984
                                    } else {
                                        const bool cmp_60 = z_6 == depth_7;  // #717
                                        bool choice_16_state = false;  // #985
                                        if (cmp_60) {  // #723
                                            choice_16_state = tid_1 < best_id.load(pixel_6);  // #719 #720 #986
                                        } else {
                                            choice_16_state = false;  // #987
                                        }
                                        choice_17_state = (bool)(choice_16_state);  // #988 #989
                                    }
                                    const bool choice_17 = (bool)(choice_17_state);  // #990
                                    if (choice_17) {  // #731
                                        best.store(pixel_6, (int32_t)(z_6));  // #728
                                        best_id.store(pixel_6, (int32_t)(tid_1));  // #730
                                    }
                                }
                                if ((hits & 128) != 0) {  // #733 #734 #758
                                    const int32_t pixel_7 = row_2 + 7;  // #735
                                    const int32_t add_45 = (span * 8) + 7;  // #736 #737
                                    const Tensor<int32_t, Position::UB> point_80 = depth.as<int32_t>()[add_45];  // #738
                                    const int32_t z_7 = point_80.load(0);  // #739
                                    const int32_t depth_8 = best.load(pixel_7);  // #741
                                    const bool cmp_63 = z_7 < depth_8;  // #742
                                    bool choice_19_state = false;  // #991
                                    if (cmp_63) {  // #752
                                        choice_19_state = true;  // #992
                                    } else {
                                        const bool cmp_64 = z_7 == depth_8;  // #743
                                        bool choice_18_state = false;  // #993
                                        if (cmp_64) {  // #749
                                            choice_18_state = tid_1 < best_id.load(pixel_7);  // #745 #746 #994
                                        } else {
                                            choice_18_state = false;  // #995
                                        }
                                        choice_19_state = (bool)(choice_18_state);  // #996 #997
                                    }
                                    const bool choice_19 = (bool)(choice_19_state);  // #998
                                    if (choice_19) {  // #757
                                        best.store(pixel_7, (int32_t)(z_7));  // #754
                                        best_id.store(pixel_7, (int32_t)(tid_1));  // #756
                                    }
                                }
                            }
                        }
                    }
                    PipeBarrier<PIPE_ALL>();  // #763
                }
            }
            const Tensor<int32_t, Position::UB> view_41 = depth64.as<int32_t>();  // #768
            const Tensor<int32_t, Position::UB> words_1 = depth64.as<int32_t>();  // #769
            ResetMask();  // #770
            vgather((__ubuf__ uint32_t*)(words_1.ptr()), depth_offsets.ptr(), (uint32_t)((uint64_t)(best.ptr()) + (uint64_t)(0)), (uint16_t)8, (uint8_t)(2));  // #770
            PipeBarrier<PIPE_ALL>();  // #771
            const int32_t cols = Min(8, width - tile_x);  // #772 #773
            const int32_t rows = Min(8, height - tile_y);  // #774 #775
            const GMTensor<int64_t> view_42 = depth_bits[((view * pixel_pitch) + ((tile_y * width) + tile_x))];  // #780
            const bool cmp_66 = cols <= 4;  // #781
            int32_t choice_20_state = 0;  // #1002
            if (cmp_66) {  // #784
                choice_20_state = 1;  // #1003
            } else {
                choice_20_state = 0;  // #1004
            }
            const int32_t choice_20 = (int32_t)(choice_20_state);  // #1005
            const int32_t sub_13 = width - cols;  // #785
            ub_to_gm_pad(view_42, depth64, rows, cols * 8, choice_20, sub_13 * 8);  // #1008 #1009 #786
            const GMTensor<int32_t> view_43 = triangle[((view * pixel_pitch) + ((tile_y * width) + tile_x))];  // #791
            ub_to_gm_pad(view_43, best_id, rows, cols * 4, 0, sub_13 * 4);  // #1010 #1011 #793
            PipeBarrier<PIPE_ALL>();  // #794
        }
    }
    return;  // #799
}
