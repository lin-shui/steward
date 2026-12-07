#pragma once
#include "tensorutils_cce.h"
using namespace ascrip;

__aicore__ inline void robocasa_batch_raster_tiles_linear_vec(GM_ADDR ranges_flat_, GM_ADDR geometry_, GM_ADDR span_meta_, GM_ADDR depth_bits_, GM_ADDR triangle_, int32_t tile_count, int32_t tiles_x, int32_t geometry_rows, int32_t span_rows, int32_t height, int32_t width, int32_t range_elements, int32_t pixel_pitch, int32_t views, GM_ADDR workspace)
{
    GMTensor<int32_t> ranges_flat((__gm__ int32_t*)ranges_flat_);
    GMTensor<float> geometry((__gm__ float*)geometry_);
    GMTensor<int32_t> span_meta((__gm__ int32_t*)span_meta_);
    GMTensor<int64_t> depth_bits((__gm__ int64_t*)depth_bits_);
    GMTensor<int32_t> triangle((__gm__ int32_t*)triangle_);
    SetAtomicNone();
    ResetMask();
    SetMaskNorm();
    SEvent<PIPE_MTE2, PIPE_S, 0, 0> ev_mte2_s_ready_1;  // guards meta #401
    SEvent<PIPE_MTE2, PIPE_V, 0, 0> ev_mte2_v_ready_1;  // guards geom, meta #404
    SEvent<PIPE_V, PIPE_MTE2, 1, 0> ev_v_mte2_valid_1;  // guards geom, meta #405
    SEvent<PIPE_V, PIPE_S, 0, 0> ev_v_s_ready_d0_1;  // guards best, coverage_bits, depth #410
    SEvent<PIPE_V, PIPE_S, 0, 1> ev_v_s_ready_d1_1;  // guards best, coverage_bits, depth #411
    const int32_t core = GetVecIdx();  // #1
    const int32_t view = ascrip::FloorMod<int32_t>(core, views);  // #2
    const int32_t idiv_1 = core / views;  // #416
    const int32_t idiv_2 = core % views;  // #417
    const int32_t vec_count = GetVecNum();  // #4
    const int32_t sub_1 = ((vec_count + views) - 1) - view;  // #5 #6 #7
    const int32_t idiv_9 = sub_1 / views;  // #424
    const int32_t idiv_10 = sub_1 % views;  // #425
    const bool idiv_11 = idiv_10 != 0;  // #426
    const bool idiv_12 = sub_1 < 0;  // #427
    const bool idiv_14 = idiv_12 != false;  // #429
    const bool idiv_15 = idiv_11 && idiv_14;  // #430
    const int32_t idiv_16 = (idiv_15) ? (1) : (0);  // #431
    const int32_t workers = idiv_9 - idiv_16;  // #8
    const GMTensor<int64_t> view_2 = depth_bits[(view * pixel_pitch)];  // #11
    const GMTensor<int64_t> depth_bits_view = depth_bits[(view * pixel_pitch)];  // #12
    const GMTensor<int32_t> view_3 = triangle[(view * pixel_pitch)];  // #13
    const GMTensor<int32_t> triangle_view = triangle[(view * pixel_pitch)];  // #14
    const GMTensor<float> view_4 = geometry[(view * (geometry_rows * 8))];  // #15
    const GMTensor<int32_t> view_5 = span_meta[(view * (span_rows * 8))];  // #16
    const Tensor<float, Position::UB> geom((uint64_t)(0));  // #17
    const Tensor<int32_t, Position::UB> meta((uint64_t)(320));  // #18
    const Tensor<float, Position::UB> xs((uint64_t)(448));  // #19
    const Tensor<int64_t, Position::UB> best((uint64_t)(480));  // #20
    const Tensor<int64_t, Position::UB> empty((uint64_t)(992));  // #21
    const Tensor<int32_t, Position::UB> best_id((uint64_t)(1504));  // #22
    const Tensor<int64_t, Position::UB> depth64((uint64_t)(1760));  // #23
    const int32_t mod = width & 7;  // #24
    const bool cmp = mod != 0;  // #25
    int32_t tiles_per_work_state = 0;  // #382
    if (cmp) {  // #28
        tiles_per_work_state = tiles_x;  // #383
    } else {
        tiles_per_work_state = 1;  // #384
    }
    const int32_t tiles_per_work = (int32_t)(tiles_per_work_state);  // #385
    const Tensor<float, Position::UB> ys((uint64_t)(2272));  // #29
    const Tensor<float, Position::UB> ax((uint64_t)(2304));  // #30
    const Tensor<float, Position::UB> ay((uint64_t)(2560));  // #31
    const Tensor<float, Position::UB> bx((uint64_t)(2816));  // #32
    const Tensor<float, Position::UB> by((uint64_t)(3072));  // #33
    const Tensor<float, Position::UB> cx((uint64_t)(3328));  // #34
    const Tensor<float, Position::UB> cy((uint64_t)(3584));  // #35
    const Tensor<float, Position::UB> scratch((uint64_t)(3840));  // #36
    const Tensor<float, Position::UB> w0((uint64_t)(4096));  // #37
    const Tensor<float, Position::UB> w1((uint64_t)(4352));  // #38
    const Tensor<float, Position::UB> w2((uint64_t)(4608));  // #39
    const Tensor<float, Position::UB> coverage((uint64_t)(4864));  // #40
    const Tensor<uint8_t, Position::UB> coverage_bits((uint64_t)(5120));  // #41
    const Tensor<float, Position::UB> ones((uint64_t)(5152));  // #42
    const Tensor<float, Position::UB> depth((uint64_t)(5408));  // #43
    SetMaskCount();  // #44
    SetVectorMask(64);  // #44
    vector_dup(ones.ptr(), (float)(1.0f), (uint8_t)(1), (uint16_t)1, 1, (uint8_t)8, 0);  // #44
    SetMaskNorm();  // #44
    ResetMask();  // #44
    for (int32_t lane = 0; lane < 64; lane += 1) {  // #386
        empty.store(lane, (int64_t)(9187343244130779135LL));  // #47
    }
    const int32_t idiv_17 = tile_count / tiles_per_work;  // #432
    const int32_t idiv_18 = tile_count % tiles_per_work;  // #433
    const bool idiv_19 = idiv_18 != 0;  // #434
    const bool idiv_20 = tile_count < 0;  // #435
    const bool idiv_21 = tiles_per_work < 0;  // #436
    const bool idiv_22 = idiv_20 != idiv_21;  // #437
    const bool idiv_23 = idiv_19 && idiv_22;  // #438
    const int32_t idiv_24 = (idiv_23) ? (1) : (0);  // #439
    const int32_t div = idiv_17 - idiv_24;  // #50
    for (int32_t work = idiv_1; ((workers) > 0 ? work < div : work > div); work += workers) {  // #396
        for (int32_t local_tile = 0; local_tile < tiles_per_work; local_tile += 1) {  // #395
            const int32_t tile = (work * tiles_per_work) + local_tile;  // #51 #52
            const int32_t tile_x = ascrip::FloorMod<int32_t>(tile, tiles_x) * 8;  // #53 #54
            const int32_t idiv_25 = tile / tiles_x;  // #440
            const int32_t idiv_26 = tile % tiles_x;  // #441
            const bool idiv_27 = idiv_26 != 0;  // #442
            const bool idiv_28 = tile < 0;  // #443
            const bool idiv_29 = tiles_x < 0;  // #444
            const bool idiv_30 = idiv_28 != idiv_29;  // #445
            const bool idiv_31 = idiv_27 && idiv_30;  // #446
            const int32_t idiv_32 = (idiv_31) ? (1) : (0);  // #447
            const int32_t div_1 = idiv_25 - idiv_32;  // #55
            const int32_t tile_y = div_1 * 8;  // #56
            xs.store(0, (float)((float)(tile_x) + 0.5f));  // #58 #59 #61
            xs.store(1, (float)((float)(tile_x + 1) + 0.5f));  // #62 #63 #64 #66
            xs.store(2, (float)((float)(tile_x + 2) + 0.5f));  // #67 #68 #69 #71
            xs.store(3, (float)((float)(tile_x + 3) + 0.5f));  // #72 #73 #74 #76
            xs.store(4, (float)((float)(tile_x + 4) + 0.5f));  // #77 #78 #79 #81
            xs.store(5, (float)((float)(tile_x + 5) + 0.5f));  // #82 #83 #84 #86
            xs.store(6, (float)((float)(tile_x + 6) + 0.5f));  // #87 #88 #89 #91
            xs.store(7, (float)((float)(tile_x + 7) + 0.5f));  // #92 #93 #94 #96
            ub_to_ub(best, empty, 1, 16, 0, 0);  // #97
            const int32_t begin = ranges_flat.load((view * range_elements) + (tile * 2));  // #99 #100 #101 #102
            const int32_t end = ranges_flat.load((view * range_elements) + ((tile * 2) + 1));  // #104 #105 #106 #107 #108
            for (int32_t packet = begin; packet < end; packet += 1) {  // #388
                const int32_t g = packet * 10;  // #109
                const int32_t m = packet * 4;  // #110
                const GMTensor<float> view_6 = geometry[((view * (geometry_rows * 8)) + (g * 8))];  // #113
                ev_v_mte2_valid_1.wait();  // #406
                gm_to_ub_pad(geom, view_6, 10, 32, 0, 0);  // #114
                const GMTensor<int32_t> view_7 = span_meta[((view * (span_rows * 8)) + (m * 8))];  // #117
                gm_to_ub_pad(meta, view_7, 4, 32, 0, 0);  // #118
                const Tensor<int32_t, Position::UB> bits = depth.as<int32_t>();  // #119
                const Tensor<int32_t, Position::UB> view_8 = meta;  // #120
                ev_mte2_v_ready_1.set();  // #407
                ev_mte2_v_ready_1.wait();  // #408
                PipeBarrier<PIPE_V>();  // c220: V-V hazard #121
                SetMaskCount();  // #121
                SetVectorMask(8);  // #121
                vconv_s322f32a(ys.ptr(), view_8.ptr(), (uint8_t)(1), (uint16_t)0, (uint16_t)0, (uint16_t)8, (uint16_t)8);  // #121
                SetMaskNorm();  // #121
                ResetMask();  // #121
                PipeBarrier<PIPE_V>();  // c220: V-V hazard #122 #123 #124
                SetMaskCount();  // #124
                SetVectorMask(8);  // #124
                vadds(ys.ptr(), ys.ptr(), (float)((float)(tile_y) + 0.5f), (uint8_t)(1), (uint16_t)0, (uint16_t)0, (uint16_t)0, (uint16_t)0);  // #124
                SetMaskNorm();  // #124
                ResetMask();  // #124
                const Tensor<float, Position::UB> view_9 = geom;  // #125
                ResetMask();  // #126
                vbrcb((__ubuf__ uint32_t*)(ax.ptr()), (__ubuf__ uint32_t*)(view_9.ptr()), (uint16_t)1, (uint16_t)8, (uint8_t)(1));  // #126
                const Tensor<float, Position::UB> view_10 = geom[8];  // #127
                ResetMask();  // #128
                vbrcb((__ubuf__ uint32_t*)(ay.ptr()), (__ubuf__ uint32_t*)(view_10.ptr()), (uint16_t)1, (uint16_t)8, (uint8_t)(1));  // #128
                const Tensor<float, Position::UB> view_11 = geom[16];  // #129
                ResetMask();  // #130
                vbrcb((__ubuf__ uint32_t*)(bx.ptr()), (__ubuf__ uint32_t*)(view_11.ptr()), (uint16_t)1, (uint16_t)8, (uint8_t)(1));  // #130
                const Tensor<float, Position::UB> view_12 = geom[24];  // #131
                ResetMask();  // #132
                vbrcb((__ubuf__ uint32_t*)(by.ptr()), (__ubuf__ uint32_t*)(view_12.ptr()), (uint16_t)1, (uint16_t)8, (uint8_t)(1));  // #132
                const Tensor<float, Position::UB> view_13 = geom[32];  // #133
                ResetMask();  // #134
                vbrcb((__ubuf__ uint32_t*)(cx.ptr()), (__ubuf__ uint32_t*)(view_13.ptr()), (uint16_t)1, (uint16_t)8, (uint8_t)(1));  // #134
                const Tensor<float, Position::UB> view_14 = geom[40];  // #135
                ResetMask();  // #136
                vbrcb((__ubuf__ uint32_t*)(cy.ptr()), (__ubuf__ uint32_t*)(view_14.ptr()), (uint16_t)1, (uint16_t)8, (uint8_t)(1));  // #136
                PipeBarrier<PIPE_V>();  // c220: V-V hazard #137
                vsub(ax.ptr(), ax.ptr(), xs.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #137
                vsub(bx.ptr(), bx.ptr(), xs.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #138
                vsub(cx.ptr(), cx.ptr(), xs.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #139
                ResetMask();  // #140
                vbrcb((__ubuf__ uint32_t*)(scratch.ptr()), (__ubuf__ uint32_t*)(ys.ptr()), (uint16_t)1, (uint16_t)8, (uint8_t)(1));  // #140
                PipeBarrier<PIPE_V>();  // c220: V-V hazard #141
                SetMaskCount();  // #141
                SetVectorMask(64);  // #141
                vsub(ay.ptr(), ay.ptr(), scratch.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #141
                SetMaskNorm();  // #141
                ResetMask();  // #141
                SetMaskCount();  // #142
                SetVectorMask(64);  // #142
                vsub(by.ptr(), by.ptr(), scratch.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #142
                SetMaskNorm();  // #142
                ResetMask();  // #142
                SetMaskCount();  // #143
                SetVectorMask(64);  // #143
                vsub(cy.ptr(), cy.ptr(), scratch.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #143
                SetMaskNorm();  // #143
                ResetMask();  // #143
                PipeBarrier<PIPE_V>();  // c220: V-V hazard #144
                SetMaskCount();  // #144
                SetVectorMask(64);  // #144
                vmul(w0.ptr(), bx.ptr(), cy.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #144
                SetMaskNorm();  // #144
                ResetMask();  // #144
                SetMaskCount();  // #145
                SetVectorMask(64);  // #145
                vmul(scratch.ptr(), cx.ptr(), by.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #145
                SetMaskNorm();  // #145
                ResetMask();  // #145
                PipeBarrier<PIPE_V>();  // c220: V-V hazard #146
                SetMaskCount();  // #146
                SetVectorMask(64);  // #146
                vsub(w0.ptr(), w0.ptr(), scratch.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #146
                SetMaskNorm();  // #146
                ResetMask();  // #146
                SetMaskCount();  // #147
                SetVectorMask(64);  // #147
                vmul(w1.ptr(), cx.ptr(), ay.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #147
                SetMaskNorm();  // #147
                ResetMask();  // #147
                PipeBarrier<PIPE_V>();  // c220: V-V hazard #148
                SetMaskCount();  // #148
                SetVectorMask(64);  // #148
                vmul(scratch.ptr(), ax.ptr(), cy.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #148
                SetMaskNorm();  // #148
                ResetMask();  // #148
                PipeBarrier<PIPE_V>();  // c220: V-V hazard #149
                SetMaskCount();  // #149
                SetVectorMask(64);  // #149
                vsub(w1.ptr(), w1.ptr(), scratch.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #149
                SetMaskNorm();  // #149
                ResetMask();  // #149
                const Tensor<float, Position::UB> view_15 = geom[72];  // #150
                PipeBarrier<PIPE_V>();  // c220: V-V hazard #151
                ResetMask();  // #151
                vbrcb((__ubuf__ uint32_t*)(scratch.ptr()), (__ubuf__ uint32_t*)(view_15.ptr()), (uint16_t)1, (uint16_t)8, (uint8_t)(1));  // #151
                PipeBarrier<PIPE_V>();  // c220: V-V hazard #152
                SetMaskCount();  // #152
                SetVectorMask(64);  // #152
                vmul(w0.ptr(), w0.ptr(), scratch.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #152
                SetMaskNorm();  // #152
                ResetMask();  // #152
                SetMaskCount();  // #153
                SetVectorMask(64);  // #153
                vmul(w1.ptr(), w1.ptr(), scratch.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #153
                SetMaskNorm();  // #153
                ResetMask();  // #153
                PipeBarrier<PIPE_V>();  // c220: V-V hazard #154
                SetMaskCount();  // #154
                SetVectorMask(64);  // #154
                vsub(w2.ptr(), ones.ptr(), w0.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #154
                SetMaskNorm();  // #154
                ResetMask();  // #154
                PipeBarrier<PIPE_V>();  // c220: V-V hazard #155
                SetMaskCount();  // #155
                SetVectorMask(64);  // #155
                vsub(w2.ptr(), w2.ptr(), w1.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #155
                SetMaskNorm();  // #155
                ResetMask();  // #155
                SetMaskCount();  // #156
                SetVectorMask(64);  // #156
                vmin(coverage.ptr(), w0.ptr(), w1.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #156
                SetMaskNorm();  // #156
                ResetMask();  // #156
                PipeBarrier<PIPE_V>();  // c220: V-V hazard #157
                SetMaskCount();  // #157
                SetVectorMask(64);  // #157
                vmin(coverage.ptr(), coverage.ptr(), w2.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #157
                SetMaskNorm();  // #157
                ResetMask();  // #157
                PipeBarrier<PIPE_V>();  // c220: V-V hazard #158
                vcmpvs_ge((__ubuf__ uint8_t*)(coverage_bits.ptr()), coverage.ptr(), (float)(0.0f), (uint8_t)(1), (uint16_t)0, (uint16_t)1, (uint16_t)0, (uint16_t)0);  // #158
                const Tensor<float, Position::UB> view_16 = geom[48];  // #159
                ResetMask();  // #160
                vbrcb((__ubuf__ uint32_t*)(scratch.ptr()), (__ubuf__ uint32_t*)(view_16.ptr()), (uint16_t)1, (uint16_t)8, (uint8_t)(1));  // #160
                PipeBarrier<PIPE_V>();  // c220: V-V hazard #161
                SetMaskCount();  // #161
                SetVectorMask(64);  // #161
                vdiv(w0.ptr(), w0.ptr(), scratch.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #161
                SetMaskNorm();  // #161
                ResetMask();  // #161
                const Tensor<float, Position::UB> view_17 = geom[56];  // #162
                PipeBarrier<PIPE_V>();  // c220: V-V hazard #163
                ResetMask();  // #163
                vbrcb((__ubuf__ uint32_t*)(scratch.ptr()), (__ubuf__ uint32_t*)(view_17.ptr()), (uint16_t)1, (uint16_t)8, (uint8_t)(1));  // #163
                PipeBarrier<PIPE_V>();  // c220: V-V hazard #164
                SetMaskCount();  // #164
                SetVectorMask(64);  // #164
                vdiv(w1.ptr(), w1.ptr(), scratch.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #164
                SetMaskNorm();  // #164
                ResetMask();  // #164
                const Tensor<float, Position::UB> view_18 = geom[64];  // #165
                PipeBarrier<PIPE_V>();  // c220: V-V hazard #166
                ResetMask();  // #166
                vbrcb((__ubuf__ uint32_t*)(scratch.ptr()), (__ubuf__ uint32_t*)(view_18.ptr()), (uint16_t)1, (uint16_t)8, (uint8_t)(1));  // #166
                PipeBarrier<PIPE_V>();  // c220: V-V hazard #167
                SetMaskCount();  // #167
                SetVectorMask(64);  // #167
                vdiv(w2.ptr(), w2.ptr(), scratch.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #167
                SetMaskNorm();  // #167
                ResetMask();  // #167
                SetMaskCount();  // #168
                SetVectorMask(64);  // #168
                vadd(w0.ptr(), w0.ptr(), w1.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #168
                SetMaskNorm();  // #168
                ResetMask();  // #168
                PipeBarrier<PIPE_V>();  // c220: V-V hazard #169
                SetMaskCount();  // #169
                SetVectorMask(64);  // #169
                vadd(w0.ptr(), w0.ptr(), w2.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #169
                SetMaskNorm();  // #169
                ResetMask();  // #169
                PipeBarrier<PIPE_V>();  // c220: V-V hazard #170
                SetMaskCount();  // #170
                SetVectorMask(64);  // #170
                vdiv(depth.ptr(), ones.ptr(), w0.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #170
                SetMaskNorm();  // #170
                ResetMask();  // #170
                ev_mte2_s_ready_1.set();  // #402
                ev_mte2_s_ready_1.wait();  // #403
                ev_v_s_ready_d1_1.set();  // #412
                ev_v_s_ready_d1_1.wait();  // #413
                for (int32_t span = 0; span < 8; span += 1) {  // #387
                    const int32_t x0 = meta.load(span + 8);  // #172 #173
                    const int32_t x1 = meta.load(span + 16);  // #175 #176
                    const int32_t hits = (int32_t)(coverage_bits.load(span));  // #178 #179
                    const int32_t hits_1 = (hits & (255 << x0)) & ((1 << x1) - 1);  // #180 #181 #182 #183 #184
                    if (hits_1 != 0) {  // #185 #330
                        const int32_t row = meta.load(span) * 8;  // #187 #188
                        const int64_t tid = (int64_t)(meta.load(span + 24)) + 2147483648LL;  // #190 #191 #192 #193
                        if ((hits_1 & 1) != 0) {  // #194 #195 #210
                            const int32_t mul_5 = span * 8;  // #197
                            const Tensor<int32_t, Position::UB> point_16 = depth.as<int32_t>()[mul_5];  // #199
                            const int32_t z = point_16.load(0);  // #200
                            const int64_t candidate = ((int64_t)(z) * 4294967296LL) + tid;  // #201 #202 #203
                            if (candidate < best.load(row)) {  // #205 #206 #209
                                best.store(row, (int64_t)(candidate));  // #208
                            }
                        }
                        if ((hits_1 & 2) != 0) {  // #211 #212 #227
                            const int32_t pixel_1 = row + 1;  // #213
                            const int32_t add_27 = (span * 8) + 1;  // #214 #215
                            const Tensor<int32_t, Position::UB> point_19 = depth.as<int32_t>()[add_27];  // #216
                            const int32_t z_1 = point_19.load(0);  // #217
                            const int64_t candidate_1 = ((int64_t)(z_1) * 4294967296LL) + tid;  // #218 #219 #220
                            if (candidate_1 < best.load(pixel_1)) {  // #222 #223 #226
                                best.store(pixel_1, (int64_t)(candidate_1));  // #225
                            }
                        }
                        if ((hits_1 & 4) != 0) {  // #228 #229 #244
                            const int32_t pixel_2 = row + 2;  // #230
                            const int32_t add_28 = (span * 8) + 2;  // #231 #232
                            const Tensor<int32_t, Position::UB> point_22 = depth.as<int32_t>()[add_28];  // #233
                            const int32_t z_2 = point_22.load(0);  // #234
                            const int64_t candidate_2 = ((int64_t)(z_2) * 4294967296LL) + tid;  // #235 #236 #237
                            if (candidate_2 < best.load(pixel_2)) {  // #239 #240 #243
                                best.store(pixel_2, (int64_t)(candidate_2));  // #242
                            }
                        }
                        if ((hits_1 & 8) != 0) {  // #245 #246 #261
                            const int32_t pixel_3 = row + 3;  // #247
                            const int32_t add_29 = (span * 8) + 3;  // #248 #249
                            const Tensor<int32_t, Position::UB> point_25 = depth.as<int32_t>()[add_29];  // #250
                            const int32_t z_3 = point_25.load(0);  // #251
                            const int64_t candidate_3 = ((int64_t)(z_3) * 4294967296LL) + tid;  // #252 #253 #254
                            if (candidate_3 < best.load(pixel_3)) {  // #256 #257 #260
                                best.store(pixel_3, (int64_t)(candidate_3));  // #259
                            }
                        }
                        if ((hits_1 & 16) != 0) {  // #262 #263 #278
                            const int32_t pixel_4 = row + 4;  // #264
                            const int32_t add_30 = (span * 8) + 4;  // #265 #266
                            const Tensor<int32_t, Position::UB> point_28 = depth.as<int32_t>()[add_30];  // #267
                            const int32_t z_4 = point_28.load(0);  // #268
                            const int64_t candidate_4 = ((int64_t)(z_4) * 4294967296LL) + tid;  // #269 #270 #271
                            if (candidate_4 < best.load(pixel_4)) {  // #273 #274 #277
                                best.store(pixel_4, (int64_t)(candidate_4));  // #276
                            }
                        }
                        if ((hits_1 & 32) != 0) {  // #279 #280 #295
                            const int32_t pixel_5 = row + 5;  // #281
                            const int32_t add_31 = (span * 8) + 5;  // #282 #283
                            const Tensor<int32_t, Position::UB> point_31 = depth.as<int32_t>()[add_31];  // #284
                            const int32_t z_5 = point_31.load(0);  // #285
                            const int64_t candidate_5 = ((int64_t)(z_5) * 4294967296LL) + tid;  // #286 #287 #288
                            if (candidate_5 < best.load(pixel_5)) {  // #290 #291 #294
                                best.store(pixel_5, (int64_t)(candidate_5));  // #293
                            }
                        }
                        if ((hits_1 & 64) != 0) {  // #296 #297 #312
                            const int32_t pixel_6 = row + 6;  // #298
                            const int32_t add_32 = (span * 8) + 6;  // #299 #300
                            const Tensor<int32_t, Position::UB> point_34 = depth.as<int32_t>()[add_32];  // #301
                            const int32_t z_6 = point_34.load(0);  // #302
                            const int64_t candidate_6 = ((int64_t)(z_6) * 4294967296LL) + tid;  // #303 #304 #305
                            if (candidate_6 < best.load(pixel_6)) {  // #307 #308 #311
                                best.store(pixel_6, (int64_t)(candidate_6));  // #310
                            }
                        }
                        if ((hits_1 & 128) != 0) {  // #313 #314 #329
                            const int32_t pixel_7 = row + 7;  // #315
                            const int32_t add_33 = (span * 8) + 7;  // #316 #317
                            const Tensor<int32_t, Position::UB> point_37 = depth.as<int32_t>()[add_33];  // #318
                            const int32_t z_7 = point_37.load(0);  // #319
                            const int64_t candidate_7 = ((int64_t)(z_7) * 4294967296LL) + tid;  // #320 #321 #322
                            if (candidate_7 < best.load(pixel_7)) {  // #324 #325 #328
                                best.store(pixel_7, (int64_t)(candidate_7));  // #327
                            }
                        }
                    }
                }
                ev_v_mte2_valid_1.set();  // #409
            }
            ev_v_s_ready_d0_1.set();  // #414
            ev_v_s_ready_d0_1.wait();  // #415
            const int32_t cols = Min(8, width - tile_x);  // #335 #336
            const int32_t rows = Min(8, height - tile_y);  // #337 #338
            PipeBarrier<PIPE_ALL>();  // #339
            for (int32_t row_1 = 0; row_1 < rows; row_1 += 1) {  // #390
                for (int32_t col = 0; col < cols; col += 1) {  // #389
                    const int32_t lane_1 = (row_1 * 8) + col;  // #340 #341
                    const int64_t key = best.load(lane_1);  // #343
                    depth64.store((row_1 * 8) + col, (int64_t)(key >> 32LL));  // #346 #347 #344 #348
                    const int64_t tid_1 = (key & 4294967295LL) + -2147483648LL;  // #349 #350
                    best_id.store(lane_1, (int32_t)((int32_t)(tid_1)));  // #351 #353
                }
            }
            const bool cmp_18 = cols <= 4;  // #358
            int32_t depth_gap_state = 0;  // #391
            if (cmp_18) {  // #361
                depth_gap_state = 1;  // #392
            } else {
                depth_gap_state = 0;  // #393
            }
            const int32_t depth_gap = (int32_t)(depth_gap_state);  // #394
            const GMTensor<int64_t> view_19 = depth_bits[((view * pixel_pitch) + ((tile_y * width) + tile_x))];  // #366
            const int32_t sub_9 = width - cols;  // #367
            ub_to_gm_pad(view_19, depth64, rows, cols * 8, depth_gap, sub_9 * 8);  // #397 #398 #368
            const GMTensor<int32_t> view_20 = triangle[((view * pixel_pitch) + ((tile_y * width) + tile_x))];  // #373
            ub_to_gm_pad(view_20, best_id, rows, cols * 4, 0, sub_9 * 4);  // #399 #400 #375
        }
    }
    return;  // #381
}
