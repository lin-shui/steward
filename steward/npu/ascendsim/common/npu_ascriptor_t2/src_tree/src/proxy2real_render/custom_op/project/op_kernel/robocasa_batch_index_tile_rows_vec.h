#pragma once
#include "tensorutils_cce.h"
using namespace ascrip;

__aicore__ inline void robocasa_batch_index_tile_rows_vec(GM_ADDR entries_, GM_ADDR entry_extent_, GM_ADDR directory_, GM_ADDR entry_lanes_, int32_t entry_capacity, int32_t index_blocks, int32_t tiles_y, int32_t row_pitch, int32_t views, GM_ADDR workspace)
{
    GMTensor<int32_t> entries((__gm__ int32_t*)entries_);
    GMTensor<int32_t> entry_extent((__gm__ int32_t*)entry_extent_);
    GMTensor<int32_t> directory((__gm__ int32_t*)directory_);
    GMTensor<int32_t> entry_lanes((__gm__ int32_t*)entry_lanes_);
    SetAtomicNone();
    ResetMask();
    SetMaskNorm();
    const int32_t core = GetVecIdx();  // #1
    const int32_t view = ascrip::FloorMod<int32_t>(core, views);  // #2
    const int32_t idiv_1 = core / views;  // #296
    const int32_t idiv_2 = core % views;  // #297
    const int32_t vec_count = GetVecNum();  // #4
    const int32_t sub_1 = ((vec_count + views) - 1) - view;  // #5 #6 #7
    const int32_t idiv_9 = sub_1 / views;  // #304
    const int32_t idiv_10 = sub_1 % views;  // #305
    const bool idiv_11 = idiv_10 != 0;  // #306
    const bool idiv_12 = sub_1 < 0;  // #307
    const bool idiv_14 = idiv_12 != false;  // #309
    const bool idiv_15 = idiv_11 && idiv_14;  // #310
    const int32_t idiv_16 = (idiv_15) ? (1) : (0);  // #311
    const int32_t workers = idiv_9 - idiv_16;  // #8
    const GMTensor<int32_t> view_1 = entries[(view * (6 * entry_capacity))];  // #9
    const GMTensor<int32_t> view_3 = directory[(view * (index_blocks * row_pitch))];  // #11
    const GMTensor<int32_t> view_4 = entry_lanes[(view * (index_blocks * 512))];  // #12
    const Tensor<int32_t, Position::UB> batch((uint64_t)(0));  // #13
    const Tensor<int32_t, Position::UB> owners((uint64_t)(5120));  // #14
    const Tensor<int32_t, Position::UB> counts((uint64_t)(7168));  // #15
    const Tensor<int32_t, Position::UB> cursors((uint64_t)(23552));  // #16
    const Tensor<int32_t, Position::UB> ranges((uint64_t)(39936));  // #17
    const Tensor<int32_t, Position::UB> lanes((uint64_t)(56320));  // #18
    const int32_t count = Min(entry_extent.load(view * 8), entry_capacity);  // #20 #21 #22
    const int32_t idiv_17 = count / 256;  // #312
    const int32_t idiv_18 = count % 256;  // #313
    const bool idiv_19 = idiv_18 != 0;  // #314
    const bool idiv_20 = count < 0;  // #315
    const bool idiv_22 = idiv_20 == false;  // #317
    const bool idiv_23 = idiv_19 && idiv_22;  // #318
    const int32_t idiv_24 = (idiv_23) ? (1) : (0);  // #319
    const int32_t ceil_div = idiv_17 + idiv_24;  // #23
    for (int32_t group = idiv_1; ((workers) > 0 ? group < ceil_div : group > ceil_div); group += workers) {  // #274
        const int32_t base = group * 256;  // #24
        const int32_t live = Min(256, count - base);  // #25 #26
        const GMTensor<int32_t> view_5 = entries[(((view * (6 * entry_capacity)) + entry_capacity) + base)];  // #29
        gm_to_ub_pad(batch, view_5, 5, 1024, (entry_capacity * 4) - 1024, 0);  // #278 #279 #30
        PipeBarrier<PIPE_V>();  // c220: V-V hazard #31
        SetMaskCount();  // #31
        SetVectorMask(row_pitch);  // #31
        vector_dup(counts.ptr(), (int32_t)(0), (uint8_t)(64), (uint16_t)1, 1, (uint8_t)8, 0);  // #31
        SetMaskNorm();  // #31
        ResetMask();  // #31
        PipeBarrier<PIPE_ALL>();  // #32
        for (int32_t lane = 0; lane < live; lane += 1) {  // #266
            const int32_t y0_ = batch.load(lane);  // #34
            const int32_t packed = batch.load(256 + lane);  // #38 #39
            const bool cmp = 0 <= y0_;  // #40
            bool choice_1_state = false;  // #202
            if (cmp) {  // #50
                const bool cmp_1 = y0_ < (tiles_y * 8);  // #41 #42
                bool choice_state = false;  // #203
                if (cmp_1) {  // #47
                    choice_state = (packed >> 16) > 0;  // #43 #44 #204
                } else {
                    choice_state = false;  // #205
                }
                choice_1_state = (bool)(choice_state);  // #206 #207
            } else {
                choice_1_state = false;  // #208
            }
            const bool choice_1 = (bool)(choice_1_state);  // #209
            int32_t first_1_state = 0;  // #210
            int32_t last_2_state = 0;  // #211
            if (choice_1) {  // #56
                const int32_t row = y0_ >> 3;  // #51
                const int32_t first = Min(tiles_y, row);  // #52
                const int32_t last_1 = Max(-1, row);  // #53
                first_1_state = first;  // #212
                last_2_state = last_1;  // #213
            } else {
                first_1_state = tiles_y;  // #214
                last_2_state = -1;  // #215
            }
            const int32_t first_1 = (int32_t)(first_1_state);  // #216
            const int32_t last_2 = (int32_t)(last_2_state);  // #217
            const int32_t y_1 = y0_ + 1;  // #57
            const int32_t packed_1 = batch.load(512 + lane);  // #59 #60
            const bool cmp_3 = 0 <= y_1;  // #61
            bool choice_3_state = false;  // #218
            if (cmp_3) {  // #71
                const bool cmp_4 = y_1 < (tiles_y * 8);  // #62 #63
                bool choice_2_state = false;  // #219
                if (cmp_4) {  // #68
                    choice_2_state = (packed_1 >> 16) > 0;  // #64 #65 #220
                } else {
                    choice_2_state = false;  // #221
                }
                choice_3_state = (bool)(choice_2_state);  // #222 #223
            } else {
                choice_3_state = false;  // #224
            }
            const bool choice_3 = (bool)(choice_3_state);  // #225
            int32_t first_3_state = 0;  // #226
            int32_t last_4_state = 0;  // #227
            if (choice_3) {  // #77
                const int32_t row_1 = y_1 >> 3;  // #72
                const int32_t first_2 = Min(first_1, row_1);  // #73
                const int32_t last_3 = Max(last_2, row_1);  // #74
                first_3_state = first_2;  // #228
                last_4_state = last_3;  // #229
            } else {
                first_3_state = first_1;  // #230
                last_4_state = last_2;  // #231
            }
            const int32_t first_3 = (int32_t)(first_3_state);  // #232
            const int32_t last_4 = (int32_t)(last_4_state);  // #233
            const int32_t y_2 = y0_ + 2;  // #78
            const int32_t packed_2 = batch.load(768 + lane);  // #80 #81
            const bool cmp_6 = 0 <= y_2;  // #82
            bool choice_5_state = false;  // #234
            if (cmp_6) {  // #92
                const bool cmp_7 = y_2 < (tiles_y * 8);  // #83 #84
                bool choice_4_state = false;  // #235
                if (cmp_7) {  // #89
                    choice_4_state = (packed_2 >> 16) > 0;  // #85 #86 #236
                } else {
                    choice_4_state = false;  // #237
                }
                choice_5_state = (bool)(choice_4_state);  // #238 #239
            } else {
                choice_5_state = false;  // #240
            }
            const bool choice_5 = (bool)(choice_5_state);  // #241
            int32_t first_5_state = 0;  // #242
            int32_t last_6_state = 0;  // #243
            if (choice_5) {  // #98
                const int32_t row_2 = y_2 >> 3;  // #93
                const int32_t first_4 = Min(first_3, row_2);  // #94
                const int32_t last_5 = Max(last_4, row_2);  // #95
                first_5_state = first_4;  // #244
                last_6_state = last_5;  // #245
            } else {
                first_5_state = first_3;  // #246
                last_6_state = last_4;  // #247
            }
            const int32_t first_5 = (int32_t)(first_5_state);  // #248
            const int32_t last_6 = (int32_t)(last_6_state);  // #249
            const int32_t y_3 = y0_ + 3;  // #99
            const int32_t packed_3 = batch.load(1024 + lane);  // #101 #102
            const bool cmp_9 = 0 <= y_3;  // #103
            bool choice_7_state = false;  // #250
            if (cmp_9) {  // #113
                const bool cmp_10 = y_3 < (tiles_y * 8);  // #104 #105
                bool choice_6_state = false;  // #251
                if (cmp_10) {  // #110
                    choice_6_state = (packed_3 >> 16) > 0;  // #106 #107 #252
                } else {
                    choice_6_state = false;  // #253
                }
                choice_7_state = (bool)(choice_6_state);  // #254 #255
            } else {
                choice_7_state = false;  // #256
            }
            const bool choice_7 = (bool)(choice_7_state);  // #257
            int32_t first_7_state = 0;  // #258
            int32_t last_8_state = 0;  // #259
            if (choice_7) {  // #119
                const int32_t row_3 = y_3 >> 3;  // #114
                const int32_t first_6 = Min(first_5, row_3);  // #115
                const int32_t last_7 = Max(last_6, row_3);  // #116
                first_7_state = first_6;  // #260
                last_8_state = last_7;  // #261
            } else {
                first_7_state = first_5;  // #262
                last_8_state = last_6;  // #263
            }
            const int32_t first_7 = (int32_t)(first_7_state);  // #264
            const int32_t last_8 = (int32_t)(last_8_state);  // #265
            owners.store(lane, (int32_t)(first_7));  // #121
            owners.store(256 + lane, (int32_t)(last_8));  // #123 #124
            if (last_8 >= 0) {  // #125 #138
                const int32_t n = counts.load(first_7);  // #127
                counts.store(first_7, (int32_t)(n + 1));  // #128 #130
                if (last_8 != first_7) {  // #131 #137
                    const int32_t n_1 = counts.load(last_8);  // #133
                    counts.store(last_8, (int32_t)(n_1 + 1));  // #134 #136
                }
            }
        }
        int32_t offset_2_state = 0;  // #267
        for (int32_t row_4 = 0; row_4 < row_pitch; row_4 += 1) {  // #270
            const int32_t offset_carry = (int32_t)(offset_2_state);  // #268
            const int32_t n_2 = counts.load(row_4);  // #143
            cursors.store(row_4, (int32_t)(offset_carry));  // #145
            ranges.store(row_4, (int32_t)((offset_carry << 9) | n_2));  // #146 #147 #149
            offset_2_state = offset_carry + n_2;  // #150 #269
        }
        const int32_t offset_2 = (int32_t)(offset_2_state);  // #271
        for (int32_t lane_1 = 0; lane_1 < live; lane_1 += 1) {  // #272
            const int32_t first_8 = owners.load(lane_1);  // #154
            const int32_t last_9 = owners.load(256 + lane_1);  // #156 #157
            if (last_9 >= 0) {  // #158 #175
                const int32_t offset_3 = cursors.load(first_8);  // #160
                lanes.store(offset_3, (int32_t)(lane_1));  // #162
                cursors.store(first_8, (int32_t)(offset_3 + 1));  // #163 #165
                if (last_9 != first_8) {  // #166 #174
                    const int32_t offset_4 = cursors.load(last_9);  // #168
                    lanes.store(offset_4, (int32_t)(lane_1));  // #170
                    cursors.store(last_9, (int32_t)(offset_4 + 1));  // #171 #173
                }
            }
        }
        const int32_t idiv_25 = offset_2 / 8;  // #320
        const int32_t idiv_26 = offset_2 % 8;  // #321
        const bool idiv_27 = idiv_26 != 0;  // #322
        const bool idiv_28 = offset_2 < 0;  // #323
        const bool idiv_30 = idiv_28 == false;  // #325
        const bool idiv_31 = idiv_27 && idiv_30;  // #326
        const int32_t idiv_32 = (idiv_31) ? (1) : (0);  // #327
        const int32_t ceil_div_1 = idiv_25 + idiv_32;  // #178
        const int32_t aligned = ceil_div_1 * 8;  // #179
        for (int32_t lane_2 = offset_2; lane_2 < aligned; lane_2 += 1) {  // #273
            lanes.store(lane_2, (int32_t)(0));  // #182
        }
        PipeBarrier<PIPE_ALL>();  // #185
        const GMTensor<int32_t> view_6 = directory[((view * (index_blocks * row_pitch)) + (group * row_pitch))];  // #188
        const Tensor<int32_t, Position::UB> view_7 = ranges;  // #189
        const int32_t sub_11 = 4096 - row_pitch;  // #287
        const int32_t idiv_33 = sub_11 / 8;  // #328
        const int32_t idiv_34 = sub_11 % 8;  // #329
        const bool idiv_35 = idiv_34 != 0;  // #330
        const bool idiv_36 = sub_11 < 0;  // #331
        const bool idiv_38 = idiv_36 != false;  // #333
        const bool idiv_39 = idiv_35 && idiv_38;  // #334
        const int32_t idiv_40 = (idiv_39) ? (1) : (0);  // #335
        const int32_t div_2 = idiv_33 - idiv_40;  // #288
        ub_to_gm_pad(view_6, view_7, 1, row_pitch * 4, div_2, 0);  // #283 #190
        if (aligned > 0) {  // #191 #197
            const GMTensor<int32_t> view_8 = entry_lanes[((view * (index_blocks * 512)) + (group * 512))];  // #194
            const Tensor<int32_t, Position::UB> view_9 = lanes;  // #195
            const int32_t sub_12 = 512 - aligned;  // #289
            const int32_t mul_9 = aligned * 4;  // #290
            const int32_t idiv_41 = sub_12 / 8;  // #336
            const int32_t idiv_42 = sub_12 % 8;  // #337
            const bool idiv_43 = idiv_42 != 0;  // #338
            const bool idiv_44 = sub_12 < 0;  // #339
            const bool idiv_46 = idiv_44 != false;  // #341
            const bool idiv_47 = idiv_43 && idiv_46;  // #342
            const int32_t idiv_48 = (idiv_47) ? (1) : (0);  // #343
            const int32_t div_3 = idiv_41 - idiv_48;  // #295
            ub_to_gm_pad(view_8, view_9, 1, mul_9, div_3, 2048 - mul_9);  // #293 #196
        }
        PipeBarrier<PIPE_ALL>();  // #198
    }
    return;  // #201
}
