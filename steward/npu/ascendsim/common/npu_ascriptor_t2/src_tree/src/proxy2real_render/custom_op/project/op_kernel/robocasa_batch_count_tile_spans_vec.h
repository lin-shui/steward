#pragma once
#include "tensorutils_cce.h"
using namespace ascrip;

__aicore__ inline void robocasa_batch_count_tile_spans_vec(GM_ADDR entries_, GM_ADDR entry_extent_, GM_ADDR directory_, GM_ADDR entry_lanes_, GM_ADDR counts_, int32_t entry_capacity, int32_t index_blocks, int32_t tiles_x, int32_t tiles_y, int32_t row_pitch, int32_t count_pitch, int32_t views, GM_ADDR workspace)
{
    GMTensor<int32_t> entries((__gm__ int32_t*)entries_);
    GMTensor<int32_t> entry_extent((__gm__ int32_t*)entry_extent_);
    GMTensor<int32_t> directory((__gm__ int32_t*)directory_);
    GMTensor<int32_t> entry_lanes((__gm__ int32_t*)entry_lanes_);
    GMTensor<int32_t> counts((__gm__ int32_t*)counts_);
    SetAtomicNone();
    ResetMask();
    SetMaskNorm();
    const int32_t core = GetVecIdx();  // #1
    const int32_t view = ascrip::FloorMod<int32_t>(core, views);  // #2
    const int32_t idiv_1 = core / views;  // #243
    const int32_t idiv_2 = core % views;  // #244
    const int32_t vec_count = GetVecNum();  // #4
    const int32_t sub_1 = ((vec_count + views) - 1) - view;  // #5 #6 #7
    const int32_t idiv_9 = sub_1 / views;  // #251
    const int32_t idiv_10 = sub_1 % views;  // #252
    const bool idiv_11 = idiv_10 != 0;  // #253
    const bool idiv_12 = sub_1 < 0;  // #254
    const bool idiv_14 = idiv_12 != false;  // #256
    const bool idiv_15 = idiv_11 && idiv_14;  // #257
    const int32_t idiv_16 = (idiv_15) ? (1) : (0);  // #258
    const int32_t workers = idiv_9 - idiv_16;  // #8
    const GMTensor<int32_t> view_1 = entries[(view * (6 * entry_capacity))];  // #9
    const GMTensor<int32_t> view_4 = entry_lanes[(view * (index_blocks * 512))];  // #12
    const GMTensor<int32_t> view_5 = counts[(view * (tiles_y * count_pitch))];  // #13
    const Tensor<int32_t, Position::UB> hist((uint64_t)(0));  // #14
    const Tensor<int32_t, Position::UB> batch((uint64_t)(128));  // #15
    const Tensor<int32_t, Position::UB> lanes((uint64_t)(6272));  // #16
    const int32_t entry_count = Min(entry_extent.load(view * 8), entry_capacity);  // #18 #19 #20
    const int32_t idiv_17 = entry_count / 256;  // #259
    const int32_t idiv_18 = entry_count % 256;  // #260
    const bool idiv_19 = idiv_18 != 0;  // #261
    const bool idiv_20 = entry_count < 0;  // #262
    const bool idiv_22 = idiv_20 == false;  // #264
    const bool idiv_23 = idiv_19 && idiv_22;  // #265
    const int32_t idiv_24 = (idiv_23) ? (1) : (0);  // #266
    const int32_t blocks = idiv_17 + idiv_24;  // #21
    const int32_t idiv_25 = tiles_x / 32;  // #267
    const int32_t idiv_26 = tiles_x % 32;  // #268
    const bool idiv_27 = idiv_26 != 0;  // #269
    const bool idiv_28 = tiles_x < 0;  // #270
    const bool idiv_30 = idiv_28 == false;  // #272
    const bool idiv_31 = idiv_27 && idiv_30;  // #273
    const int32_t idiv_32 = (idiv_31) ? (1) : (0);  // #274
    const int32_t groups = idiv_25 + idiv_32;  // #22
    const int32_t mul_1 = tiles_y * groups;  // #23
    for (int32_t work = idiv_1; ((workers) > 0 ? work < mul_1 : work > mul_1); work += workers) {  // #221
        const int32_t row = work / groups;  // #24
        const int32_t first = (work - (row * groups)) * 32;  // #25 #26 #27
        const int32_t min_ = Min(first + 32, tiles_x);  // #28 #29
        const int32_t row_y = row * 8;  // #30
        PipeBarrier<PIPE_V>();  // c220: V-V hazard #31
        SetMaskCount();  // #31
        SetVectorMask(32);  // #31
        vector_dup(hist.ptr(), (int32_t)(0), (uint8_t)(1), (uint16_t)1, 1, (uint8_t)8, 0);  // #31
        SetMaskNorm();  // #31
        ResetMask();  // #31
        for (int32_t group = 0; group < blocks; group += 1) {  // #220
            const int32_t record = directory.load(((view * (index_blocks * row_pitch)) + (group * row_pitch)) + row);  // #33 #34 #35 #36 #37 #38
            const int32_t count = record & 511;  // #39
            if (count > 0) {  // #40 #185
                const int32_t base = group * 256;  // #41
                const int32_t start = record >> 9;  // #42
                const int32_t aligned = (start >> 3) << 3;  // #43 #44
                const int32_t add_4 = start + count;  // #45
                const int32_t idiv_33 = add_4 / 8;  // #275
                const int32_t idiv_34 = add_4 % 8;  // #276
                const bool idiv_35 = idiv_34 != 0;  // #277
                const bool idiv_36 = add_4 < 0;  // #278
                const bool idiv_38 = idiv_36 == false;  // #280
                const bool idiv_39 = idiv_35 && idiv_38;  // #281
                const int32_t idiv_40 = (idiv_39) ? (1) : (0);  // #282
                const int32_t ceil_div = idiv_33 + idiv_40;  // #46
                const int32_t end = ceil_div * 8;  // #47
                const GMTensor<int32_t> view_6 = entries[((view * (6 * entry_capacity)) + base)];  // #50
                gm_to_ub_pad(batch, view_6, 6, 1024, (entry_capacity * 4) - 1024, 0);  // #225 #226 #51
                const Tensor<int32_t, Position::UB> view_7 = lanes;  // #53 #52
                const int32_t sub_6 = end - aligned;  // #56
                const GMTensor<int32_t> view_8 = entry_lanes[(((view * (index_blocks * 512)) + (group * 512)) + aligned)];  // #57
                const int32_t sub_12 = 512 - sub_6;  // #229
                const int32_t mul_8 = sub_6 * 4;  // #230
                const int32_t idiv_41 = sub_12 / 8;  // #283
                const int32_t idiv_42 = sub_12 % 8;  // #284
                const bool idiv_43 = idiv_42 != 0;  // #285
                const bool idiv_44 = sub_12 < 0;  // #286
                const bool idiv_46 = idiv_44 != false;  // #288
                const bool idiv_47 = idiv_43 && idiv_46;  // #289
                const int32_t idiv_48 = (idiv_47) ? (1) : (0);  // #290
                const int32_t div_2 = idiv_41 - idiv_48;  // #235
                gm_to_ub_pad(view_7, view_8, 1, mul_8, 2048 - mul_8, div_2);  // #233 #58
                PipeBarrier<PIPE_ALL>();  // #59
                const int32_t first_lane = start - aligned;  // #60
                const int32_t add_7 = first_lane + count;  // #61
                for (int32_t i = first_lane; i < add_7; i += 1) {  // #219
                    const int32_t q = lanes.load(i);  // #63
                    const int32_t y0_ = batch.load(256 + q);  // #65 #66
                    const bool cmp_1 = row_y <= y0_;  // #68
                    bool choice_state = false;  // #199
                    if (cmp_1) {  // #73
                        choice_state = y0_ < (row_y + 8);  // #69 #70 #200
                    } else {
                        choice_state = false;  // #201
                    }
                    const bool choice = (bool)(choice_state);  // #202
                    if (choice) {  // #95
                        const int32_t packed = batch.load(512 + q);  // #75 #76
                        const int32_t start_1 = packed & 65535;  // #77
                        const int32_t stop = start_1 + (packed >> 16);  // #78 #79
                        const int32_t begin = Max(first, start_1 >> 3);  // #80 #81
                        const int32_t end_1 = Min(min_, (stop + 7) >> 3);  // #82 #83 #84
                        if (start_1 < stop) {  // #85 #94
                            for (int32_t col = begin; col < end_1; col += 1) {  // #203
                                const int32_t k = col - first;  // #86
                                const int32_t n = hist.load(k);  // #88
                                hist.store(k, (int32_t)(n + 1));  // #89 #91
                            }
                        }
                    }
                    const int32_t y_1 = y0_ + 1;  // #96
                    const bool cmp_4 = row_y <= y_1;  // #97
                    bool choice_1_state = false;  // #204
                    if (cmp_4) {  // #102
                        choice_1_state = y_1 < (row_y + 8);  // #98 #99 #205
                    } else {
                        choice_1_state = false;  // #206
                    }
                    const bool choice_1 = (bool)(choice_1_state);  // #207
                    if (choice_1) {  // #124
                        const int32_t packed_1 = batch.load(768 + q);  // #104 #105
                        const int32_t start_2 = packed_1 & 65535;  // #106
                        const int32_t stop_1 = start_2 + (packed_1 >> 16);  // #107 #108
                        const int32_t begin_1 = Max(first, start_2 >> 3);  // #109 #110
                        const int32_t end_2 = Min(min_, (stop_1 + 7) >> 3);  // #111 #112 #113
                        if (start_2 < stop_1) {  // #114 #123
                            for (int32_t col_1 = begin_1; col_1 < end_2; col_1 += 1) {  // #208
                                const int32_t k_1 = col_1 - first;  // #115
                                const int32_t n_1 = hist.load(k_1);  // #117
                                hist.store(k_1, (int32_t)(n_1 + 1));  // #118 #120
                            }
                        }
                    }
                    const int32_t y_2 = y0_ + 2;  // #125
                    const bool cmp_7 = row_y <= y_2;  // #126
                    bool choice_2_state = false;  // #209
                    if (cmp_7) {  // #131
                        choice_2_state = y_2 < (row_y + 8);  // #127 #128 #210
                    } else {
                        choice_2_state = false;  // #211
                    }
                    const bool choice_2 = (bool)(choice_2_state);  // #212
                    if (choice_2) {  // #153
                        const int32_t packed_2 = batch.load(1024 + q);  // #133 #134
                        const int32_t start_3 = packed_2 & 65535;  // #135
                        const int32_t stop_2 = start_3 + (packed_2 >> 16);  // #136 #137
                        const int32_t begin_2 = Max(first, start_3 >> 3);  // #138 #139
                        const int32_t end_3 = Min(min_, (stop_2 + 7) >> 3);  // #140 #141 #142
                        if (start_3 < stop_2) {  // #143 #152
                            for (int32_t col_2 = begin_2; col_2 < end_3; col_2 += 1) {  // #213
                                const int32_t k_2 = col_2 - first;  // #144
                                const int32_t n_2 = hist.load(k_2);  // #146
                                hist.store(k_2, (int32_t)(n_2 + 1));  // #147 #149
                            }
                        }
                    }
                    const int32_t y_3 = y0_ + 3;  // #154
                    const bool cmp_10 = row_y <= y_3;  // #155
                    bool choice_3_state = false;  // #214
                    if (cmp_10) {  // #160
                        choice_3_state = y_3 < (row_y + 8);  // #156 #157 #215
                    } else {
                        choice_3_state = false;  // #216
                    }
                    const bool choice_3 = (bool)(choice_3_state);  // #217
                    if (choice_3) {  // #182
                        const int32_t packed_3 = batch.load(1280 + q);  // #162 #163
                        const int32_t start_4 = packed_3 & 65535;  // #164
                        const int32_t stop_3 = start_4 + (packed_3 >> 16);  // #165 #166
                        const int32_t begin_3 = Max(first, start_4 >> 3);  // #167 #168
                        const int32_t end_4 = Min(min_, (stop_3 + 7) >> 3);  // #169 #170 #171
                        if (start_4 < stop_3) {  // #172 #181
                            for (int32_t col_3 = begin_3; col_3 < end_4; col_3 += 1) {  // #218
                                const int32_t k_3 = col_3 - first;  // #173
                                const int32_t n_3 = hist.load(k_3);  // #175
                                hist.store(k_3, (int32_t)(n_3 + 1));  // #176 #178
                            }
                        }
                    }
                }
            }
        }
        PipeBarrier<PIPE_ALL>();  // #188
        const GMTensor<int32_t> view_9 = counts[(((view * (tiles_y * count_pitch)) + (row * count_pitch)) + first)];  // #193
        ub_to_gm_pad(view_9, hist, 1, 128, 0, (count_pitch * 4) - 128);  // #239 #240 #194
        PipeBarrier<PIPE_ALL>();  // #195
    }
    return;  // #198
}
