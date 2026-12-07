#pragma once
#include "tensorutils_cce.h"
using namespace ascrip;

__aicore__ inline void robocasa_batch_emit_row_spans_vec(GM_ADDR slot_geometry_, GM_ADDR slot_info_, GM_ADDR group_ranges_, GM_ADDR slot_extent_, GM_ADDR entries_, int32_t slot_capacity, int32_t group_count, int32_t entry_capacity, int32_t max_side, int32_t views, GM_ADDR workspace)
{
    GMTensor<float> slot_geometry((__gm__ float*)slot_geometry_);
    GMTensor<int32_t> slot_info((__gm__ int32_t*)slot_info_);
    GMTensor<int32_t> group_ranges((__gm__ int32_t*)group_ranges_);
    GMTensor<int32_t> slot_extent((__gm__ int32_t*)slot_extent_);
    GMTensor<int32_t> entries((__gm__ int32_t*)entries_);
    SetAtomicNone();
    ResetMask();
    SetMaskNorm();
    SEvent<PIPE_MTE2, PIPE_S, 0, 0> ev_mte2_s_ready_1;  // guards geo, info #488
    const int32_t core = GetVecIdx();  // #1
    const int32_t view = ascrip::FloorMod<int32_t>(core, views);  // #2
    const int32_t idiv_1 = core / views;  // #491
    const int32_t idiv_2 = core % views;  // #492
    const int32_t vec_count = GetVecNum();  // #4
    const int32_t sub_1 = ((vec_count + views) - 1) - view;  // #5 #6 #7
    const int32_t idiv_9 = sub_1 / views;  // #499
    const int32_t idiv_10 = sub_1 % views;  // #500
    const bool idiv_11 = idiv_10 != 0;  // #501
    const bool idiv_12 = sub_1 < 0;  // #502
    const bool idiv_14 = idiv_12 != false;  // #504
    const bool idiv_15 = idiv_11 && idiv_14;  // #505
    const int32_t idiv_16 = (idiv_15) ? (1) : (0);  // #506
    const int32_t workers = idiv_9 - idiv_16;  // #8
    const GMTensor<float> view_1 = slot_geometry[(view * (11 * slot_capacity))];  // #9
    const GMTensor<int32_t> view_2 = slot_info[(view * (6 * slot_capacity))];  // #10
    const GMTensor<int32_t> view_5 = entries[(view * (6 * entry_capacity))];  // #13
    const Tensor<float, Position::UB> geo((uint64_t)(0));  // #14
    const Tensor<int32_t, Position::UB> info((uint64_t)(11264));  // #15
    const Tensor<int32_t, Position::UB> stage((uint64_t)(15360));  // #16
    const int32_t slot_count = Min(slot_extent.load(view * 8), slot_capacity);  // #18 #19 #20
    for (int32_t group = idiv_1; ((workers) > 0 ? group < group_count : group > group_count); group += workers) {  // #459
        const int32_t begin = group_ranges.load((view * (group_count * 8)) + (group * 8));  // #22 #23 #24 #25 #26
        const int32_t end = group_ranges.load(((view * (group_count * 8)) + (group * 8)) + 1);  // #28 #29 #30 #31 #32 #33
        if (begin < end) {  // #34 #314
            const int32_t base = group * 256;  // #35
            const int32_t live = Min(256, slot_count - base);  // #36 #37
            const GMTensor<float> view_6 = slot_geometry[((view * (11 * slot_capacity)) + base)];  // #40
            const int32_t sub_28 = (slot_capacity * 4) - 1024;  // #463 #464
            gm_to_ub_pad(geo, view_6, 11, 1024, sub_28, 0);  // #41
            const GMTensor<int32_t> view_7 = slot_info[(((view * (6 * slot_capacity)) + (2 * slot_capacity)) + base)];  // #44
            gm_to_ub_pad(info, view_7, 4, 1024, sub_28, 0);  // #45
            PipeBarrier<PIPE_ALL>();  // #46
            int32_t cursor_4_state = begin;  // #319
            int32_t used_6_state = 0;  // #320
            ev_mte2_s_ready_1.set();  // #489
            ev_mte2_s_ready_1.wait();  // #490
            for (int32_t lane = 0; lane < live; lane += 1) {  // #455
                const int32_t cursor_carry = (int32_t)(cursor_4_state);  // #321
                const int32_t used_carry = (int32_t)(used_6_state);  // #322
                const float ua = geo.load(lane);  // #49
                const float va = geo.load(256 + lane);  // #51 #52
                const float ub = geo.load(512 + lane);  // #54 #55
                const float vb = geo.load(768 + lane);  // #57 #58
                const float uc = geo.load(1024 + lane);  // #60 #61
                const float vc = geo.load(1280 + lane);  // #63 #64
                const float area = geo.load(2304 + lane);  // #66 #67
                const float xmax_vertex = max((float)(max((float)(((ua) < 0 ? -(ua) : (ua))), (float)(((ub) < 0 ? -(ub) : (ub))))), (float)(((uc) < 0 ? -(uc) : (uc))));  // #68 #69 #70 #71 #72
                const float ymax_vertex = max((float)(max((float)(((va) < 0 ? -(va) : (va))), (float)(((vb) < 0 ? -(vb) : (vb))))), (float)(((vc) < 0 ? -(vc) : (vc))));  // #73 #74 #75 #76 #77
                const float d = (max((float)(xmax_vertex), (float)(ymax_vertex)) + (float)(max_side)) + 2.0f;  // #78 #79 #80 #81
                const float margin = 1e-10f * (((area) < 0 ? -(area) : (area)) + (d * d));  // #82 #83 #84 #85
                const bool cmp_1 = ((area) < 0 ? -(area) : (area)) > 0.0f;  // #86 #87
                bool tight_state = false;  // #323
                if (cmp_1) {  // #91
                    tight_state = margin < 1e+30f;  // #88 #324
                } else {
                    tight_state = cmp_1;  // #325
                }
                const bool tight = (bool)(tight_state);  // #326
                const bool cmp_3 = area > 0.0f;  // #92
                float choice_state = 0.0f;  // #327
                if (cmp_3) {  // #95
                    choice_state = 1.0f;  // #328
                } else {
                    choice_state = -1.0f;  // #329
                }
                const float choice = (float)(choice_state);  // #330
                const float sign = (float)(choice);  // #96
                const float mul_8 = sign * (vb - vc);  // #97 #98
                const float mul_9 = sign * (vc - va);  // #99 #100
                const float mul_10 = sign * (va - vb);  // #101 #102
                const int32_t xmin = info.load(lane);  // #104
                const int32_t ymin = info.load(256 + lane);  // #106 #107
                const int32_t load_1 = info.load(512 + lane);  // #109 #110
                const int32_t xmax = (xmin + load_1) - 1;  // #111 #112
                const int32_t y_end = ymin + info.load(768 + lane);  // #114 #115 #116
                int32_t cursor_3_state = cursor_carry;  // #331
                int32_t used_5_state = used_carry;  // #332
                for (int32_t band = ymin; band < y_end; band += 4) {  // #450
                    const int32_t cursor_carry_1 = (int32_t)(cursor_3_state);  // #333
                    const int32_t used_carry_1 = (int32_t)(used_5_state);  // #334
                    const bool cmp_4 = (cursor_carry_1 + used_carry_1) < end;  // #117 #118
                    int32_t cursor_2_state = 0;  // #335
                    int32_t used_4_state = 0;  // #336
                    if (cmp_4) {  // #274
                        stage.store(used_carry_1, (int32_t)(base + lane));  // #119 #121
                        stage.store(64 + used_carry_1, (int32_t)(band));  // #123 #124
                        for (int32_t row = 0; row < 4; row += 1) {  // #433
                            const int32_t add_21 = band + row;  // #125
                            const bool cmp_5 = add_21 < y_end;  // #127
                            int32_t packed_state = 0;  // #337
                            if (cmp_5) {  // #251
                                int32_t result_5_state = 0;  // #338
                                if (tight) {  // #248
                                    const float py = (float)(add_21) + 0.5f;  // #128 #129
                                    const float lo = (float)(-1e+18f);  // #130
                                    const float hi = (float)(1e+18f);  // #131
                                    const float mul_13 = sign * ((ub * (vc - py)) - (uc * (vb - py)));  // #132 #133 #134 #135 #136 #137
                                    const bool cmp_6 = mul_8 != 0.0f;  // #138
                                    bool empty_1_state = false;  // #339
                                    float hi_3_state = 0.0f;  // #340
                                    float lo_3_state = 0.0f;  // #341
                                    if (cmp_6) {  // #155
                                        const float boundary = (-(margin) - mul_13) / mul_8;  // #139 #140 #141
                                        const bool cmp_7 = mul_8 > 0.0f;  // #142
                                        float hi_2_state = 0.0f;  // #342
                                        float lo_2_state = 0.0f;  // #343
                                        if (cmp_7) {  // #147
                                            const float lo_1 = max((float)(lo), (float)(boundary));  // #143
                                            hi_2_state = hi;  // #344
                                            lo_2_state = lo_1;  // #345
                                        } else {
                                            hi_2_state = min((float)(hi), (float)(boundary));  // #144 #346
                                            lo_2_state = lo;  // #347
                                        }
                                        const float hi_2 = (float)(hi_2_state);  // #348
                                        const float lo_2 = (float)(lo_2_state);  // #349
                                        empty_1_state = false;  // #350
                                        hi_3_state = hi_2;  // #351
                                        lo_3_state = lo_2;  // #352
                                    } else {
                                        const bool cmp_8 = mul_13 < -(margin);  // #148 #149
                                        bool empty_state = false;  // #353
                                        if (cmp_8) {  // #152
                                            empty_state = true;  // #354
                                        } else {
                                            empty_state = false;  // #355
                                        }
                                        empty_1_state = (bool)(empty_state);  // #356 #357
                                        hi_3_state = hi;  // #358
                                        lo_3_state = lo;  // #359
                                    }
                                    const bool empty_1 = (bool)(empty_1_state);  // #360
                                    const float hi_3 = (float)(hi_3_state);  // #361
                                    const float lo_3 = (float)(lo_3_state);  // #362
                                    const float mul_16 = sign * ((uc * (va - py)) - (ua * (vc - py)));  // #156 #157 #158 #159 #160 #161
                                    const bool cmp_9 = mul_9 != 0.0f;  // #162
                                    bool empty_3_state = false;  // #363
                                    float hi_6_state = 0.0f;  // #364
                                    float lo_6_state = 0.0f;  // #365
                                    if (cmp_9) {  // #179
                                        const float boundary_1 = (-(margin) - mul_16) / mul_9;  // #163 #164 #165
                                        const bool cmp_10 = mul_9 > 0.0f;  // #166
                                        float hi_5_state = 0.0f;  // #366
                                        float lo_5_state = 0.0f;  // #367
                                        if (cmp_10) {  // #171
                                            const float lo_4 = max((float)(lo_3), (float)(boundary_1));  // #167
                                            hi_5_state = hi_3;  // #368
                                            lo_5_state = lo_4;  // #369
                                        } else {
                                            hi_5_state = min((float)(hi_3), (float)(boundary_1));  // #168 #370
                                            lo_5_state = lo_3;  // #371
                                        }
                                        const float hi_5 = (float)(hi_5_state);  // #372
                                        const float lo_5 = (float)(lo_5_state);  // #373
                                        empty_3_state = empty_1;  // #374
                                        hi_6_state = hi_5;  // #375
                                        lo_6_state = lo_5;  // #376
                                    } else {
                                        const bool cmp_11 = mul_16 < -(margin);  // #172 #173
                                        bool empty_2_state = false;  // #377
                                        if (cmp_11) {  // #176
                                            empty_2_state = true;  // #378
                                        } else {
                                            empty_2_state = empty_1;  // #379
                                        }
                                        empty_3_state = (bool)(empty_2_state);  // #380 #381
                                        hi_6_state = hi_3;  // #382
                                        lo_6_state = lo_3;  // #383
                                    }
                                    const bool empty_3 = (bool)(empty_3_state);  // #384
                                    const float hi_6 = (float)(hi_6_state);  // #385
                                    const float lo_6 = (float)(lo_6_state);  // #386
                                    const float mul_19 = sign * ((ua * (vb - py)) - (ub * (va - py)));  // #180 #181 #182 #183 #184 #185
                                    const bool cmp_12 = mul_10 != 0.0f;  // #186
                                    bool empty_5_state = false;  // #387
                                    float hi_9_state = 0.0f;  // #388
                                    float lo_9_state = 0.0f;  // #389
                                    if (cmp_12) {  // #203
                                        const float boundary_2 = (-(margin) - mul_19) / mul_10;  // #187 #188 #189
                                        const bool cmp_13 = mul_10 > 0.0f;  // #190
                                        float hi_8_state = 0.0f;  // #390
                                        float lo_8_state = 0.0f;  // #391
                                        if (cmp_13) {  // #195
                                            const float lo_7 = max((float)(lo_6), (float)(boundary_2));  // #191
                                            hi_8_state = hi_6;  // #392
                                            lo_8_state = lo_7;  // #393
                                        } else {
                                            hi_8_state = min((float)(hi_6), (float)(boundary_2));  // #192 #394
                                            lo_8_state = lo_6;  // #395
                                        }
                                        const float hi_8 = (float)(hi_8_state);  // #396
                                        const float lo_8 = (float)(lo_8_state);  // #397
                                        empty_5_state = empty_3;  // #398
                                        hi_9_state = hi_8;  // #399
                                        lo_9_state = lo_8;  // #400
                                    } else {
                                        const bool cmp_14 = mul_19 < -(margin);  // #196 #197
                                        bool empty_4_state = false;  // #401
                                        if (cmp_14) {  // #200
                                            empty_4_state = true;  // #402
                                        } else {
                                            empty_4_state = empty_3;  // #403
                                        }
                                        empty_5_state = (bool)(empty_4_state);  // #404 #405
                                        hi_9_state = hi_6;  // #406
                                        lo_9_state = lo_6;  // #407
                                    }
                                    const bool empty_5 = (bool)(empty_5_state);  // #408
                                    const float hi_9 = (float)(hi_9_state);  // #409
                                    const float lo_9 = (float)(lo_9_state);  // #410
                                    const bool not_ = !(empty_5);  // #204
                                    int32_t result_3_state = 0;  // #411
                                    if (not_) {  // #241
                                        const float lower = max((float)((float)(xmin)), (float)(min((float)(lo_9 - 0.5f), (float)((float)(xmax + 1)))));  // #205 #206 #207 #208 #209 #210
                                        const float upper = min((float)((float)(xmax)), (float)(max((float)(hi_9 - 0.5f), (float)((float)(xmin - 1)))));  // #211 #212 #213 #214 #215 #216
                                        const int32_t x0 = (int32_t)(lower);  // #217
                                        const int32_t x1 = (int32_t)(upper);  // #218
                                        const bool cmp_15 = (float)(x0) < lower;  // #219 #220
                                        int32_t x0_2_state = 0;  // #412
                                        if (cmp_15) {  // #224
                                            x0_2_state = x0 + 1;  // #221 #413
                                        } else {
                                            x0_2_state = x0;  // #414
                                        }
                                        const int32_t x0_2 = (int32_t)(x0_2_state);  // #415
                                        const bool cmp_16 = (float)(x1) > upper;  // #225 #226
                                        int32_t x1_2_state = 0;  // #416
                                        if (cmp_16) {  // #230
                                            x1_2_state = x1 - 1;  // #227 #417
                                        } else {
                                            x1_2_state = x1;  // #418
                                        }
                                        const int32_t x1_2 = (int32_t)(x1_2_state);  // #419
                                        const bool cmp_17 = x0_2 <= x1_2;  // #231
                                        int32_t result_2_state = 0;  // #420
                                        if (cmp_17) {  // #238
                                            result_2_state = x0_2 | (((x1_2 - x0_2) + 1) << 16);  // #232 #233 #234 #235 #421
                                        } else {
                                            result_2_state = 0;  // #422
                                        }
                                        result_3_state = (int32_t)(result_2_state);  // #423 #424
                                    } else {
                                        result_3_state = 0;  // #425
                                    }
                                    result_5_state = (int32_t)(result_3_state);  // #426 #427
                                } else {
                                    result_5_state = xmin | (load_1 << 16);  // #244 #245 #428
                                }
                                packed_state = (int32_t)(result_5_state);  // #429 #430
                            } else {
                                packed_state = 0;  // #431
                            }
                            const int32_t packed = (int32_t)(packed_state);  // #432
                            const int32_t add_25 = row + 2;  // #252
                            stage.store((add_25 * 64) + used_carry_1, (int32_t)(packed));  // #254 #255 #256
                        }
                        const int32_t used_1 = used_carry_1 + 1;  // #259
                        const bool cmp_18 = used_1 == 64;  // #260
                        int32_t cursor_1_state = 0;  // #434
                        int32_t used_3_state = 0;  // #435
                        if (cmp_18) {  // #271
                            PipeBarrier<PIPE_ALL>();  // #261
                            const GMTensor<int32_t> view_8 = entries[((view * (6 * entry_capacity)) + cursor_carry_1)];  // #264
                            ub_to_gm_pad(view_8, stage, 6, 256, 0, (entry_capacity * 4) - 256);  // #477 #478 #265
                            PipeBarrier<PIPE_ALL>();  // #266
                            cursor_1_state = cursor_carry_1 + 64;  // #262 #436
                            used_3_state = 0;  // #437
                        } else {
                            cursor_1_state = cursor_carry_1;  // #438
                            used_3_state = used_1;  // #439
                        }
                        const int32_t cursor_1 = (int32_t)(cursor_1_state);  // #440
                        const int32_t used_3 = (int32_t)(used_3_state);  // #441
                        cursor_2_state = cursor_1;  // #442
                        used_4_state = used_3;  // #443
                    } else {
                        cursor_2_state = cursor_carry_1;  // #444
                        used_4_state = used_carry_1;  // #445
                    }
                    const int32_t cursor_2 = (int32_t)(cursor_2_state);  // #446
                    const int32_t used_4 = (int32_t)(used_4_state);  // #447
                    cursor_3_state = cursor_2;  // #448
                    used_5_state = used_4;  // #449
                }
                const int32_t cursor_3 = (int32_t)(cursor_3_state);  // #451
                const int32_t used_5 = (int32_t)(used_5_state);  // #452
                cursor_4_state = cursor_3;  // #453
                used_6_state = used_5;  // #454
            }
            const int32_t cursor_4 = (int32_t)(cursor_4_state);  // #456
            const int32_t used_6 = (int32_t)(used_6_state);  // #457
            const int32_t tail = end - cursor_4;  // #279
            if (tail > 0) {  // #280 #313
                for (int32_t lane_1 = used_6; lane_1 < tail; lane_1 += 1) {  // #458
                    stage.store(lane_1, (int32_t)(0));  // #283
                    stage.store(64 + lane_1, (int32_t)(0));  // #285 #287
                    stage.store(128 + lane_1, (int32_t)(0));  // #289 #291
                    stage.store(192 + lane_1, (int32_t)(0));  // #293 #295
                    stage.store(256 + lane_1, (int32_t)(0));  // #297 #299
                    stage.store(320 + lane_1, (int32_t)(0));  // #301 #303
                }
                PipeBarrier<PIPE_ALL>();  // #306
                const int32_t sub_26 = end - cursor_4;  // #308
                const GMTensor<int32_t> view_9 = entries[((view * (6 * entry_capacity)) + cursor_4)];  // #309
                const Tensor<int32_t, Position::UB> view_10 = stage;  // #310
                const int32_t mul_27 = sub_26 * 4;  // #482
                const int32_t sub_38 = 64 - sub_26;  // #486
                const int32_t idiv_17 = sub_38 / 8;  // #507
                const int32_t idiv_18 = sub_38 % 8;  // #508
                const bool idiv_19 = idiv_18 != 0;  // #509
                const bool idiv_20 = sub_38 < 0;  // #510
                const bool idiv_22 = idiv_20 != false;  // #512
                const bool idiv_23 = idiv_19 && idiv_22;  // #513
                const int32_t idiv_24 = (idiv_23) ? (1) : (0);  // #514
                const int32_t div_4 = idiv_17 - idiv_24;  // #487
                ub_to_gm_pad(view_9, view_10, 6, mul_27, div_4, (entry_capacity * 4) - mul_27);  // #484 #485 #311
                PipeBarrier<PIPE_ALL>();  // #312
            }
        }
    }
    return;  // #318
}
