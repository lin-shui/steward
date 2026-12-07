#pragma once
#include "tensorutils_cce.h"
using namespace ascrip;

__aicore__ inline void robocasa_batch_pack_tile_spans_vec(GM_ADDR entries_, GM_ADDR slot_geometry_, GM_ADDR slot_info_, GM_ADDR ranges_flat_, GM_ADDR entry_extent_, GM_ADDR directory_, GM_ADDR entry_lanes_, GM_ADDR geometry_, GM_ADDR span_meta_, int32_t entry_capacity, int32_t slot_capacity, int32_t index_blocks, int32_t row_pitch, int32_t tiles_x, int32_t tile_count, int32_t geometry_rows, int32_t span_rows, int32_t range_elements, int32_t views, GM_ADDR workspace)
{
    GMTensor<int32_t> entries((__gm__ int32_t*)entries_);
    GMTensor<float> slot_geometry((__gm__ float*)slot_geometry_);
    GMTensor<int32_t> slot_info((__gm__ int32_t*)slot_info_);
    GMTensor<int32_t> ranges_flat((__gm__ int32_t*)ranges_flat_);
    GMTensor<int32_t> entry_extent((__gm__ int32_t*)entry_extent_);
    GMTensor<int32_t> directory((__gm__ int32_t*)directory_);
    GMTensor<int32_t> entry_lanes((__gm__ int32_t*)entry_lanes_);
    GMTensor<float> geometry((__gm__ float*)geometry_);
    GMTensor<int32_t> span_meta((__gm__ int32_t*)span_meta_);
    SetAtomicNone();
    ResetMask();
    SetMaskNorm();
    const int32_t core = GetVecIdx();  // #1
    const int32_t view = ascrip::FloorMod<int32_t>(core, views);  // #2
    const int32_t idiv_1 = core / views;  // #801
    const int32_t idiv_2 = core % views;  // #802
    const int32_t vec_count = GetVecNum();  // #4
    const int32_t sub_1 = ((vec_count + views) - 1) - view;  // #5 #6 #7
    const int32_t idiv_9 = sub_1 / views;  // #809
    const int32_t idiv_10 = sub_1 % views;  // #810
    const bool idiv_11 = idiv_10 != 0;  // #811
    const bool idiv_12 = sub_1 < 0;  // #812
    const bool idiv_14 = idiv_12 != false;  // #814
    const bool idiv_15 = idiv_11 && idiv_14;  // #815
    const int32_t idiv_16 = (idiv_15) ? (1) : (0);  // #816
    const int32_t workers = idiv_9 - idiv_16;  // #8
    const GMTensor<int32_t> view_2 = entries[(view * (6 * entry_capacity))];  // #11
    const GMTensor<int32_t> view_7 = entry_lanes[(view * (index_blocks * 512))];  // #16
    const GMTensor<float> view_8 = geometry[(view * (geometry_rows * 8))];  // #17
    const GMTensor<int32_t> view_9 = span_meta[(view * (span_rows * 8))];  // #18
    const Tensor<int32_t, Position::UB> batch((uint64_t)(0));  // #19
    const Tensor<int32_t, Position::UB> lanes((uint64_t)(6144));  // #20
    const Tensor<int32_t, Position::UB> starts((uint64_t)(8192));  // #21
    const Tensor<int32_t, Position::UB> cursor((uint64_t)(8320));  // #22
    const Tensor<float, Position::UB> gbuf((uint64_t)(8448));  // #23
    const Tensor<int32_t, Position::UB> mbuf((uint64_t)(49408));  // #24
    const int32_t entry_count = Min(entry_extent.load(view * 8), entry_capacity);  // #28 #29 #30
    const int32_t idiv_17 = entry_count / 256;  // #817
    const int32_t idiv_18 = entry_count % 256;  // #818
    const bool idiv_19 = idiv_18 != 0;  // #819
    const bool idiv_20 = entry_count < 0;  // #820
    const bool idiv_22 = idiv_20 == false;  // #822
    const bool idiv_23 = idiv_19 && idiv_22;  // #823
    const int32_t idiv_24 = (idiv_23) ? (1) : (0);  // #824
    const int32_t blocks = idiv_17 + idiv_24;  // #31
    const int32_t idiv_25 = tiles_x / 32;  // #825
    const int32_t idiv_26 = tiles_x % 32;  // #826
    const bool idiv_27 = idiv_26 != 0;  // #827
    const bool idiv_28 = tiles_x < 0;  // #828
    const bool idiv_30 = idiv_28 == false;  // #830
    const bool idiv_31 = idiv_27 && idiv_30;  // #831
    const int32_t idiv_32 = (idiv_31) ? (1) : (0);  // #832
    const int32_t groups = idiv_25 + idiv_32;  // #32
    const int32_t tiles_y = tile_count / tiles_x;  // #33
    const int32_t limit = (geometry_rows / 10) * 8;  // #34 #35
    const int32_t mul_1 = tiles_y * groups;  // #36
    for (int32_t work = idiv_1; ((workers) > 0 ? work < mul_1 : work > mul_1); work += workers) {  // #776
        const int32_t row = work / groups;  // #37
        const int32_t first = (work - (row * groups)) * 32;  // #38 #39 #40
        const int32_t min_ = Min(first + 32, tiles_x);  // #41 #42
        const int32_t row_y = row * 8;  // #43
        for (int32_t col = first; col < min_; col += 1) {  // #763
            const int32_t add_2 = (row * tiles_x) + col;  // #44 #45
            const int32_t offset = ranges_flat.load((view * range_elements) + (add_2 * 2));  // #47 #48 #49 #50
            const int32_t sub_3 = col - first;  // #51
            starts.store(sub_3, (int32_t)(offset));  // #53
            cursor.store(sub_3, (int32_t)(8 * offset));  // #54 #57
        }
        PipeBarrier<PIPE_ALL>();  // #60
        for (int32_t group = 0; group < blocks; group += 1) {  // #769
            const int32_t record = directory.load(((view * (index_blocks * row_pitch)) + (group * row_pitch)) + row);  // #62 #63 #64 #65 #66 #67
            const int32_t count = record & 511;  // #68
            if (count > 0) {  // #69 #645
                const int32_t base = group * 256;  // #70
                const int32_t start = record >> 9;  // #71
                const int32_t aligned = (start >> 3) << 3;  // #72 #73
                const int32_t add_6 = start + count;  // #74
                const int32_t idiv_33 = add_6 / 8;  // #833
                const int32_t idiv_34 = add_6 % 8;  // #834
                const bool idiv_35 = idiv_34 != 0;  // #835
                const bool idiv_36 = add_6 < 0;  // #836
                const bool idiv_38 = idiv_36 == false;  // #838
                const bool idiv_39 = idiv_35 && idiv_38;  // #839
                const int32_t idiv_40 = (idiv_39) ? (1) : (0);  // #840
                const int32_t ceil_div = idiv_33 + idiv_40;  // #75
                const int32_t end = ceil_div * 8;  // #76
                const GMTensor<int32_t> view_10 = entries[((view * (6 * entry_capacity)) + base)];  // #79
                gm_to_ub_pad(batch, view_10, 6, 1024, (entry_capacity * 4) - 1024, 0);  // #790 #791 #80
                const Tensor<int32_t, Position::UB> view_11 = lanes;  // #82 #81
                const int32_t sub_8 = end - aligned;  // #85
                const GMTensor<int32_t> view_12 = entry_lanes[(((view * (index_blocks * 512)) + (group * 512)) + aligned)];  // #86
                const int32_t sub_49 = 512 - sub_8;  // #794
                const int32_t mul_112 = sub_8 * 4;  // #795
                const int32_t idiv_41 = sub_49 / 8;  // #841
                const int32_t idiv_42 = sub_49 % 8;  // #842
                const bool idiv_43 = idiv_42 != 0;  // #843
                const bool idiv_44 = sub_49 < 0;  // #844
                const bool idiv_46 = idiv_44 != false;  // #846
                const bool idiv_47 = idiv_43 && idiv_46;  // #847
                const int32_t idiv_48 = (idiv_47) ? (1) : (0);  // #848
                const int32_t div_2 = idiv_41 - idiv_48;  // #800
                gm_to_ub_pad(view_11, view_12, 1, mul_112, 2048 - mul_112, div_2);  // #798 #87
                PipeBarrier<PIPE_ALL>();  // #88
                const int32_t first_lane = start - aligned;  // #89
                const int32_t add_9 = first_lane + count;  // #90
                for (int32_t i = first_lane; i < add_9; i += 1) {  // #768
                    const int32_t q = lanes.load(i);  // #92
                    const int32_t y0_ = batch.load(256 + q);  // #94 #95
                    const int32_t slot = batch.load(q);  // #97
                    const int32_t triangle = slot_info.load((view * (6 * slot_capacity)) + slot);  // #99 #100 #101 #102
                    const float load_1 = slot_geometry.load((view * (11 * slot_capacity)) + slot);  // #104 #105 #106 #107
                    const float load_2 = slot_geometry.load(((view * (11 * slot_capacity)) + slot_capacity) + slot);  // #109 #110 #111 #112 #113
                    const float load_3 = slot_geometry.load(((view * (11 * slot_capacity)) + (2 * slot_capacity)) + slot);  // #115 #116 #117 #118 #119 #120
                    const float load_4 = slot_geometry.load(((view * (11 * slot_capacity)) + (3 * slot_capacity)) + slot);  // #122 #123 #124 #125 #126 #127
                    const float load_5 = slot_geometry.load(((view * (11 * slot_capacity)) + (4 * slot_capacity)) + slot);  // #129 #130 #131 #132 #133 #134
                    const float load_6 = slot_geometry.load(((view * (11 * slot_capacity)) + (5 * slot_capacity)) + slot);  // #136 #137 #138 #139 #140 #141
                    const float load_7 = slot_geometry.load(((view * (11 * slot_capacity)) + (6 * slot_capacity)) + slot);  // #143 #144 #145 #146 #147 #148
                    const float load_8 = slot_geometry.load(((view * (11 * slot_capacity)) + (7 * slot_capacity)) + slot);  // #150 #151 #152 #153 #154 #155
                    const float load_9 = slot_geometry.load(((view * (11 * slot_capacity)) + (8 * slot_capacity)) + slot);  // #157 #158 #159 #160 #161 #162
                    const float load_10 = slot_geometry.load(((view * (11 * slot_capacity)) + (10 * slot_capacity)) + slot);  // #164 #165 #166 #167 #168 #169
                    const int32_t local_y = y0_ - row_y;  // #170
                    if ((uint32_t)(local_y) < 8U) {  // #172 #173 #288
                        const int32_t packed = batch.load(512 + q);  // #175 #176
                        if (packed >= 65536) {  // #177 #287
                            const int32_t start_1 = packed & 65535;  // #178
                            const int32_t stop = start_1 + (packed >> 16);  // #179 #180
                            const int32_t begin = Max(first, start_1 >> 3);  // #181 #182
                            const int32_t end_1 = Min(min_, (stop + 7) >> 3);  // #183 #184 #185
                            for (int32_t col_1 = begin; col_1 < end_1; col_1 += 1) {  // #764
                                const int32_t k = col_1 - first;  // #186
                                const int32_t position = cursor.load(k);  // #188
                                if (position < limit) {  // #189 #284
                                    cursor.store(k, (int32_t)(position + 1));  // #190 #192
                                    const int32_t shr_4 = position >> 3;  // #193
                                    const int32_t and_ = position & 7;  // #194
                                    const int32_t buffer = (k * 4) + (shr_4 & 3);  // #195 #196 #197
                                    const int32_t tile_x = col_1 * 8;  // #198
                                    const int32_t lo = Max(start_1 - tile_x, 0);  // #199 #200
                                    const int32_t hi = Min(stop - tile_x, 8);  // #201 #202
                                    const int32_t geometry_lane = (80 * buffer) + and_;  // #203 #204
                                    const int32_t meta_lane = (32 * buffer) + and_;  // #205 #206
                                    gbuf.store(geometry_lane, (float)(load_1));  // #209
                                    gbuf.store(geometry_lane + 8, (float)(load_2));  // #210 #212
                                    gbuf.store(geometry_lane + 16, (float)(load_3));  // #213 #215
                                    gbuf.store(geometry_lane + 24, (float)(load_4));  // #216 #218
                                    gbuf.store(geometry_lane + 32, (float)(load_5));  // #219 #221
                                    gbuf.store(geometry_lane + 40, (float)(load_6));  // #222 #224
                                    gbuf.store(geometry_lane + 48, (float)(load_7));  // #225 #227
                                    gbuf.store(geometry_lane + 56, (float)(load_8));  // #228 #230
                                    gbuf.store(geometry_lane + 64, (float)(load_9));  // #231 #233
                                    gbuf.store(geometry_lane + 72, (float)(load_10));  // #234 #236
                                    mbuf.store(meta_lane, (int32_t)(local_y));  // #238
                                    mbuf.store(meta_lane + 8, (int32_t)(lo));  // #239 #241
                                    mbuf.store(meta_lane + 16, (int32_t)(hi));  // #242 #244
                                    mbuf.store(meta_lane + 24, (int32_t)(triangle));  // #245 #247
                                    if ((position & 31) == 31) {  // #248 #249 #283
                                        const int32_t start_2 = starts.load(k);  // #251
                                        const int32_t first_1 = Max(start_2, shr_4 - 3);  // #252 #253
                                        const int32_t buffer_1 = (k * 4) + (first_1 & 3);  // #254 #255 #256
                                        const int32_t sub_12 = (shr_4 + 1) - first_1;  // #257 #258
                                        const int32_t mul_44 = 10 * first_1;  // #259
                                        const int32_t mul_45 = 4 * first_1;  // #260
                                        const int32_t mul_46 = 10 * buffer_1;  // #261
                                        const int32_t mul_47 = 4 * buffer_1;  // #262
                                        const int32_t mul_48 = 10 * sub_12;  // #263
                                        const int32_t mul_49 = 4 * sub_12;  // #264
                                        PipeBarrier<PIPE_ALL>();  // #265
                                        const GMTensor<float> view_13 = geometry[((view * (geometry_rows * 8)) + (mul_44 * 8))];  // #268 #266 #267
                                        const Tensor<float, Position::UB> view_14 = gbuf[(mul_46 * 8)];  // #271 #269 #270
                                        ub_to_gm_pad(view_13, view_14, 1, (8 * mul_48) * 4, 0, 0);  // #272 #777 #273
                                        const GMTensor<int32_t> view_15 = span_meta[((view * (span_rows * 8)) + (mul_45 * 8))];  // #276 #274 #275
                                        const Tensor<int32_t, Position::UB> view_16 = mbuf[(mul_47 * 8)];  // #279 #277 #278
                                        ub_to_gm_pad(view_15, view_16, 1, (8 * mul_49) * 4, 0, 0);  // #280 #778 #281
                                        PipeBarrier<PIPE_ALL>();  // #282
                                    }
                                }
                            }
                        }
                    }
                    const int32_t y_1 = local_y + 1;  // #289
                    if ((uint32_t)(y_1) < 8U) {  // #290 #291 #406
                        const int32_t packed_1 = batch.load(768 + q);  // #293 #294
                        if (packed_1 >= 65536) {  // #295 #405
                            const int32_t start_3 = packed_1 & 65535;  // #296
                            const int32_t stop_1 = start_3 + (packed_1 >> 16);  // #297 #298
                            const int32_t begin_1 = Max(first, start_3 >> 3);  // #299 #300
                            const int32_t end_2 = Min(min_, (stop_1 + 7) >> 3);  // #301 #302 #303
                            for (int32_t col_2 = begin_1; col_2 < end_2; col_2 += 1) {  // #765
                                const int32_t k_1 = col_2 - first;  // #304
                                const int32_t position_1 = cursor.load(k_1);  // #306
                                if (position_1 < limit) {  // #307 #402
                                    cursor.store(k_1, (int32_t)(position_1 + 1));  // #308 #310
                                    const int32_t shr_8 = position_1 >> 3;  // #311
                                    const int32_t and_4 = position_1 & 7;  // #312
                                    const int32_t buffer_2 = (k_1 * 4) + (shr_8 & 3);  // #313 #314 #315
                                    const int32_t tile_x_1 = col_2 * 8;  // #316
                                    const int32_t lo_1 = Max(start_3 - tile_x_1, 0);  // #317 #318
                                    const int32_t hi_1 = Min(stop_1 - tile_x_1, 8);  // #319 #320
                                    const int32_t geometry_lane_1 = (80 * buffer_2) + and_4;  // #321 #322
                                    const int32_t meta_lane_1 = (32 * buffer_2) + and_4;  // #323 #324
                                    gbuf.store(geometry_lane_1, (float)(load_1));  // #327
                                    gbuf.store(geometry_lane_1 + 8, (float)(load_2));  // #328 #330
                                    gbuf.store(geometry_lane_1 + 16, (float)(load_3));  // #331 #333
                                    gbuf.store(geometry_lane_1 + 24, (float)(load_4));  // #334 #336
                                    gbuf.store(geometry_lane_1 + 32, (float)(load_5));  // #337 #339
                                    gbuf.store(geometry_lane_1 + 40, (float)(load_6));  // #340 #342
                                    gbuf.store(geometry_lane_1 + 48, (float)(load_7));  // #343 #345
                                    gbuf.store(geometry_lane_1 + 56, (float)(load_8));  // #346 #348
                                    gbuf.store(geometry_lane_1 + 64, (float)(load_9));  // #349 #351
                                    gbuf.store(geometry_lane_1 + 72, (float)(load_10));  // #352 #354
                                    mbuf.store(meta_lane_1, (int32_t)(y_1));  // #356
                                    mbuf.store(meta_lane_1 + 8, (int32_t)(lo_1));  // #357 #359
                                    mbuf.store(meta_lane_1 + 16, (int32_t)(hi_1));  // #360 #362
                                    mbuf.store(meta_lane_1 + 24, (int32_t)(triangle));  // #363 #365
                                    if ((position_1 & 31) == 31) {  // #366 #367 #401
                                        const int32_t start_4 = starts.load(k_1);  // #369
                                        const int32_t first_2 = Max(start_4, shr_8 - 3);  // #370 #371
                                        const int32_t buffer_3 = (k_1 * 4) + (first_2 & 3);  // #372 #373 #374
                                        const int32_t sub_20 = (shr_8 + 1) - first_2;  // #375 #376
                                        const int32_t mul_56 = 10 * first_2;  // #377
                                        const int32_t mul_57 = 4 * first_2;  // #378
                                        const int32_t mul_58 = 10 * buffer_3;  // #379
                                        const int32_t mul_59 = 4 * buffer_3;  // #380
                                        const int32_t mul_60 = 10 * sub_20;  // #381
                                        const int32_t mul_61 = 4 * sub_20;  // #382
                                        PipeBarrier<PIPE_ALL>();  // #383
                                        const GMTensor<float> view_17 = geometry[((view * (geometry_rows * 8)) + (mul_56 * 8))];  // #386 #384 #385
                                        const Tensor<float, Position::UB> view_18 = gbuf[(mul_58 * 8)];  // #389 #387 #388
                                        ub_to_gm_pad(view_17, view_18, 1, (8 * mul_60) * 4, 0, 0);  // #390 #779 #391
                                        const GMTensor<int32_t> view_19 = span_meta[((view * (span_rows * 8)) + (mul_57 * 8))];  // #394 #392 #393
                                        const Tensor<int32_t, Position::UB> view_20 = mbuf[(mul_59 * 8)];  // #397 #395 #396
                                        ub_to_gm_pad(view_19, view_20, 1, (8 * mul_61) * 4, 0, 0);  // #398 #780 #399
                                        PipeBarrier<PIPE_ALL>();  // #400
                                    }
                                }
                            }
                        }
                    }
                    const int32_t y_2 = local_y + 2;  // #407
                    if ((uint32_t)(y_2) < 8U) {  // #408 #409 #524
                        const int32_t packed_2 = batch.load(1024 + q);  // #411 #412
                        if (packed_2 >= 65536) {  // #413 #523
                            const int32_t start_5 = packed_2 & 65535;  // #414
                            const int32_t stop_2 = start_5 + (packed_2 >> 16);  // #415 #416
                            const int32_t begin_2 = Max(first, start_5 >> 3);  // #417 #418
                            const int32_t end_3 = Min(min_, (stop_2 + 7) >> 3);  // #419 #420 #421
                            for (int32_t col_3 = begin_2; col_3 < end_3; col_3 += 1) {  // #766
                                const int32_t k_2 = col_3 - first;  // #422
                                const int32_t position_2 = cursor.load(k_2);  // #424
                                if (position_2 < limit) {  // #425 #520
                                    cursor.store(k_2, (int32_t)(position_2 + 1));  // #426 #428
                                    const int32_t shr_12 = position_2 >> 3;  // #429
                                    const int32_t and_8 = position_2 & 7;  // #430
                                    const int32_t buffer_4 = (k_2 * 4) + (shr_12 & 3);  // #431 #432 #433
                                    const int32_t tile_x_2 = col_3 * 8;  // #434
                                    const int32_t lo_2 = Max(start_5 - tile_x_2, 0);  // #435 #436
                                    const int32_t hi_2 = Min(stop_2 - tile_x_2, 8);  // #437 #438
                                    const int32_t geometry_lane_2 = (80 * buffer_4) + and_8;  // #439 #440
                                    const int32_t meta_lane_2 = (32 * buffer_4) + and_8;  // #441 #442
                                    gbuf.store(geometry_lane_2, (float)(load_1));  // #445
                                    gbuf.store(geometry_lane_2 + 8, (float)(load_2));  // #446 #448
                                    gbuf.store(geometry_lane_2 + 16, (float)(load_3));  // #449 #451
                                    gbuf.store(geometry_lane_2 + 24, (float)(load_4));  // #452 #454
                                    gbuf.store(geometry_lane_2 + 32, (float)(load_5));  // #455 #457
                                    gbuf.store(geometry_lane_2 + 40, (float)(load_6));  // #458 #460
                                    gbuf.store(geometry_lane_2 + 48, (float)(load_7));  // #461 #463
                                    gbuf.store(geometry_lane_2 + 56, (float)(load_8));  // #464 #466
                                    gbuf.store(geometry_lane_2 + 64, (float)(load_9));  // #467 #469
                                    gbuf.store(geometry_lane_2 + 72, (float)(load_10));  // #470 #472
                                    mbuf.store(meta_lane_2, (int32_t)(y_2));  // #474
                                    mbuf.store(meta_lane_2 + 8, (int32_t)(lo_2));  // #475 #477
                                    mbuf.store(meta_lane_2 + 16, (int32_t)(hi_2));  // #478 #480
                                    mbuf.store(meta_lane_2 + 24, (int32_t)(triangle));  // #481 #483
                                    if ((position_2 & 31) == 31) {  // #484 #485 #519
                                        const int32_t start_6 = starts.load(k_2);  // #487
                                        const int32_t first_3 = Max(start_6, shr_12 - 3);  // #488 #489
                                        const int32_t buffer_5 = (k_2 * 4) + (first_3 & 3);  // #490 #491 #492
                                        const int32_t sub_28 = (shr_12 + 1) - first_3;  // #493 #494
                                        const int32_t mul_68 = 10 * first_3;  // #495
                                        const int32_t mul_69 = 4 * first_3;  // #496
                                        const int32_t mul_70 = 10 * buffer_5;  // #497
                                        const int32_t mul_71 = 4 * buffer_5;  // #498
                                        const int32_t mul_72 = 10 * sub_28;  // #499
                                        const int32_t mul_73 = 4 * sub_28;  // #500
                                        PipeBarrier<PIPE_ALL>();  // #501
                                        const GMTensor<float> view_21 = geometry[((view * (geometry_rows * 8)) + (mul_68 * 8))];  // #504 #502 #503
                                        const Tensor<float, Position::UB> view_22 = gbuf[(mul_70 * 8)];  // #507 #505 #506
                                        ub_to_gm_pad(view_21, view_22, 1, (8 * mul_72) * 4, 0, 0);  // #508 #781 #509
                                        const GMTensor<int32_t> view_23 = span_meta[((view * (span_rows * 8)) + (mul_69 * 8))];  // #512 #510 #511
                                        const Tensor<int32_t, Position::UB> view_24 = mbuf[(mul_71 * 8)];  // #515 #513 #514
                                        ub_to_gm_pad(view_23, view_24, 1, (8 * mul_73) * 4, 0, 0);  // #516 #782 #517
                                        PipeBarrier<PIPE_ALL>();  // #518
                                    }
                                }
                            }
                        }
                    }
                    const int32_t y_3 = local_y + 3;  // #525
                    if ((uint32_t)(y_3) < 8U) {  // #526 #527 #642
                        const int32_t packed_3 = batch.load(1280 + q);  // #529 #530
                        if (packed_3 >= 65536) {  // #531 #641
                            const int32_t start_7 = packed_3 & 65535;  // #532
                            const int32_t stop_3 = start_7 + (packed_3 >> 16);  // #533 #534
                            const int32_t begin_3 = Max(first, start_7 >> 3);  // #535 #536
                            const int32_t end_4 = Min(min_, (stop_3 + 7) >> 3);  // #537 #538 #539
                            for (int32_t col_4 = begin_3; col_4 < end_4; col_4 += 1) {  // #767
                                const int32_t k_3 = col_4 - first;  // #540
                                const int32_t position_3 = cursor.load(k_3);  // #542
                                if (position_3 < limit) {  // #543 #638
                                    cursor.store(k_3, (int32_t)(position_3 + 1));  // #544 #546
                                    const int32_t shr_16 = position_3 >> 3;  // #547
                                    const int32_t and_12 = position_3 & 7;  // #548
                                    const int32_t buffer_6 = (k_3 * 4) + (shr_16 & 3);  // #549 #550 #551
                                    const int32_t tile_x_3 = col_4 * 8;  // #552
                                    const int32_t lo_3 = Max(start_7 - tile_x_3, 0);  // #553 #554
                                    const int32_t hi_3 = Min(stop_3 - tile_x_3, 8);  // #555 #556
                                    const int32_t geometry_lane_3 = (80 * buffer_6) + and_12;  // #557 #558
                                    const int32_t meta_lane_3 = (32 * buffer_6) + and_12;  // #559 #560
                                    gbuf.store(geometry_lane_3, (float)(load_1));  // #563
                                    gbuf.store(geometry_lane_3 + 8, (float)(load_2));  // #564 #566
                                    gbuf.store(geometry_lane_3 + 16, (float)(load_3));  // #567 #569
                                    gbuf.store(geometry_lane_3 + 24, (float)(load_4));  // #570 #572
                                    gbuf.store(geometry_lane_3 + 32, (float)(load_5));  // #573 #575
                                    gbuf.store(geometry_lane_3 + 40, (float)(load_6));  // #576 #578
                                    gbuf.store(geometry_lane_3 + 48, (float)(load_7));  // #579 #581
                                    gbuf.store(geometry_lane_3 + 56, (float)(load_8));  // #582 #584
                                    gbuf.store(geometry_lane_3 + 64, (float)(load_9));  // #585 #587
                                    gbuf.store(geometry_lane_3 + 72, (float)(load_10));  // #588 #590
                                    mbuf.store(meta_lane_3, (int32_t)(y_3));  // #592
                                    mbuf.store(meta_lane_3 + 8, (int32_t)(lo_3));  // #593 #595
                                    mbuf.store(meta_lane_3 + 16, (int32_t)(hi_3));  // #596 #598
                                    mbuf.store(meta_lane_3 + 24, (int32_t)(triangle));  // #599 #601
                                    if ((position_3 & 31) == 31) {  // #602 #603 #637
                                        const int32_t start_8 = starts.load(k_3);  // #605
                                        const int32_t first_4 = Max(start_8, shr_16 - 3);  // #606 #607
                                        const int32_t buffer_7 = (k_3 * 4) + (first_4 & 3);  // #608 #609 #610
                                        const int32_t sub_36 = (shr_16 + 1) - first_4;  // #611 #612
                                        const int32_t mul_80 = 10 * first_4;  // #613
                                        const int32_t mul_81 = 4 * first_4;  // #614
                                        const int32_t mul_82 = 10 * buffer_7;  // #615
                                        const int32_t mul_83 = 4 * buffer_7;  // #616
                                        const int32_t mul_84 = 10 * sub_36;  // #617
                                        const int32_t mul_85 = 4 * sub_36;  // #618
                                        PipeBarrier<PIPE_ALL>();  // #619
                                        const GMTensor<float> view_25 = geometry[((view * (geometry_rows * 8)) + (mul_80 * 8))];  // #622 #620 #621
                                        const Tensor<float, Position::UB> view_26 = gbuf[(mul_82 * 8)];  // #625 #623 #624
                                        ub_to_gm_pad(view_25, view_26, 1, (8 * mul_84) * 4, 0, 0);  // #626 #783 #627
                                        const GMTensor<int32_t> view_27 = span_meta[((view * (span_rows * 8)) + (mul_81 * 8))];  // #630 #628 #629
                                        const Tensor<int32_t, Position::UB> view_28 = mbuf[(mul_83 * 8)];  // #633 #631 #632
                                        ub_to_gm_pad(view_27, view_28, 1, (8 * mul_85) * 4, 0, 0);  // #634 #784 #635
                                        PipeBarrier<PIPE_ALL>();  // #636
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        for (int32_t col_5 = first; col_5 < min_; col_5 += 1) {  // #775
            const int32_t k_4 = col_5 - first;  // #648
            const int32_t position_4 = cursor.load(k_4);  // #650
            const int32_t shr_17 = position_4 >> 3;  // #651
            const int32_t and_16 = position_4 & 7;  // #652
            const int32_t buffer_8 = (k_4 * 4) + (shr_17 & 3);  // #653 #654 #655
            if (and_16 != 0) {  // #656 #718
                for (int32_t lane = and_16; lane < 8; lane += 1) {  // #770
                    const int32_t geometry_lane_4 = (80 * buffer_8) + lane;  // #657 #658
                    const int32_t meta_lane_4 = (32 * buffer_8) + lane;  // #659 #660
                    gbuf.store(geometry_lane_4, (float)(0.0f));  // #663 #664
                    gbuf.store(geometry_lane_4 + 8, (float)(0.0f));  // #665 #667 #668
                    gbuf.store(geometry_lane_4 + 16, (float)(0.0f));  // #669 #671 #672
                    gbuf.store(geometry_lane_4 + 24, (float)(0.0f));  // #673 #675 #676
                    gbuf.store(geometry_lane_4 + 32, (float)(0.0f));  // #677 #679 #680
                    gbuf.store(geometry_lane_4 + 40, (float)(0.0f));  // #681 #683 #684
                    gbuf.store(geometry_lane_4 + 48, (float)(1.0f));  // #685 #687 #688
                    gbuf.store(geometry_lane_4 + 56, (float)(1.0f));  // #689 #691 #692
                    gbuf.store(geometry_lane_4 + 64, (float)(1.0f));  // #693 #695 #696
                    gbuf.store(geometry_lane_4 + 72, (float)(0.0f));  // #697 #699 #700
                    mbuf.store(meta_lane_4, (int32_t)(0));  // #703
                    mbuf.store(meta_lane_4 + 8, (int32_t)(0));  // #704 #707
                    mbuf.store(meta_lane_4 + 16, (int32_t)(0));  // #708 #711
                    mbuf.store(meta_lane_4 + 24, (int32_t)(2147483647));  // #712 #715
                }
            }
            const bool cmp_18 = and_16 != 0;  // #719
            int32_t choice_state = 0;  // #771
            if (cmp_18) {  // #722
                choice_state = 1;  // #772
            } else {
                choice_state = 0;  // #773
            }
            const int32_t choice = (int32_t)(choice_state);  // #774
            const int32_t end_5 = shr_17 + choice;  // #723
            const int32_t start_9 = starts.load(k_4);  // #725
            const int32_t first_5 = Max(start_9, shr_17 & -4);  // #726 #727
            if (first_5 < end_5) {  // #728 #757
                const int32_t buffer_9 = (k_4 * 4) + (first_5 & 3);  // #729 #730 #731
                const int32_t sub_41 = end_5 - first_5;  // #732
                const int32_t mul_92 = 10 * first_5;  // #733
                const int32_t mul_93 = 4 * first_5;  // #734
                const int32_t mul_94 = 10 * buffer_9;  // #735
                const int32_t mul_95 = 4 * buffer_9;  // #736
                const int32_t mul_96 = 10 * sub_41;  // #737
                const int32_t mul_97 = 4 * sub_41;  // #738
                PipeBarrier<PIPE_ALL>();  // #739
                const GMTensor<float> view_29 = geometry[((view * (geometry_rows * 8)) + (mul_92 * 8))];  // #742 #740 #741
                const Tensor<float, Position::UB> view_30 = gbuf[(mul_94 * 8)];  // #745 #743 #744
                ub_to_gm_pad(view_29, view_30, 1, (8 * mul_96) * 4, 0, 0);  // #746 #785 #747
                const GMTensor<int32_t> view_31 = span_meta[((view * (span_rows * 8)) + (mul_93 * 8))];  // #750 #748 #749
                const Tensor<int32_t, Position::UB> view_32 = mbuf[(mul_95 * 8)];  // #753 #751 #752
                ub_to_gm_pad(view_31, view_32, 1, (8 * mul_97) * 4, 0, 0);  // #754 #786 #755
                PipeBarrier<PIPE_ALL>();  // #756
            }
        }
    }
    return;  // #762
}
