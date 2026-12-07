#pragma once
#include "tensorutils_cce.h"
using namespace ascrip;

__aicore__ inline void robocasa_batch_lod_sample_vec(GM_ADDR sf_, GM_ADDR si_, GM_ADDR mip_widths_, GM_ADDR mip_heights_, GM_ADDR mip_offsets_, GM_ADDR level_counts_, GM_ADDR atlas_, GM_ADDR rgb_, GM_ADDR status_, int32_t pixels, int32_t pitch, int32_t blocks, int32_t mip_elements, int32_t slot_count, int32_t mip_stride, int64_t texture_elements, int32_t rgb_elements, int32_t rgb_pitch, int32_t views, GM_ADDR workspace)
{
    GMTensor<float> sf((__gm__ float*)sf_);
    GMTensor<int64_t> si((__gm__ int64_t*)si_);
    GMTensor<int64_t> mip_widths((__gm__ int64_t*)mip_widths_);
    GMTensor<int64_t> mip_heights((__gm__ int64_t*)mip_heights_);
    GMTensor<int64_t> mip_offsets((__gm__ int64_t*)mip_offsets_);
    GMTensor<int64_t> level_counts((__gm__ int64_t*)level_counts_);
    GMTensor<float> atlas((__gm__ float*)atlas_);
    GMTensor<uint8_t> rgb((__gm__ uint8_t*)rgb_);
    GMTensor<int32_t> status((__gm__ int32_t*)status_);
    SetAtomicNone();
    ResetMask();
    SetMaskNorm();
    const int32_t core = GetVecIdx();  // #1
    const int32_t view = ascrip::FloorMod<int32_t>(core, views);  // #2
    const int32_t idiv_1 = core / views;  // #1498
    const int32_t idiv_2 = core % views;  // #1499
    const int32_t vec_count = GetVecNum();  // #4
    const int32_t sub_1 = ((vec_count + views) - 1) - view;  // #5 #6 #7
    const int32_t idiv_9 = sub_1 / views;  // #1506
    const int32_t idiv_10 = sub_1 % views;  // #1507
    const bool idiv_11 = idiv_10 != 0;  // #1508
    const bool idiv_12 = sub_1 < 0;  // #1509
    const bool idiv_14 = idiv_12 != false;  // #1511
    const bool idiv_15 = idiv_11 && idiv_14;  // #1512
    const int32_t idiv_16 = (idiv_15) ? (1) : (0);  // #1513
    const int32_t workers = idiv_9 - idiv_16;  // #8
    const Tensor<float, Position::UB> uv((uint64_t)(0));  // #9
    const Tensor<int64_t, Position::UB> info((uint64_t)(1536));  // #10
    const Tensor<int64_t, Position::UB> bases((uint64_t)(4096));  // #11
    const Tensor<float, Position::UB> sizes((uint64_t)(5120));  // #12
    const Tensor<float, Position::UB> footprints((uint64_t)(5632));  // #13
    const Tensor<float, Position::UB> lod((uint64_t)(6144));  // #14
    const Tensor<float, Position::UB> ln2((uint64_t)(6400));  // #15
    const Tensor<float, Position::UB> work((uint64_t)(6656));  // #16
    const Tensor<int64_t, Position::UB> widths((uint64_t)(7168));  // #17
    const Tensor<int64_t, Position::UB> heights((uint64_t)(23552));  // #18
    const Tensor<int64_t, Position::UB> offsets((uint64_t)(39936));  // #19
    const Tensor<int64_t, Position::UB> levels((uint64_t)(56320));  // #20
    const bool cache_ready = mip_elements <= 2048;  // #21
    if (cache_ready) {  // #26
        const int32_t mul_70 = mip_elements * 8;  // #1473
        gm_to_ub_pad(widths, mip_widths, 1, mul_70, 0, 0);  // #22
        gm_to_ub_pad(heights, mip_heights, 1, mul_70, 0, 0);  // #23
        gm_to_ub_pad(offsets, mip_offsets, 1, mul_70, 0, 0);  // #24
        gm_to_ub_pad(levels, level_counts, 1, slot_count * 8, 0, 0);  // #1476 #25
    }
    SetMaskCount();  // #27
    SetVectorMask(64);  // #27
    vector_dup(ln2.ptr(), (float)(0.6931471805599453f), (uint8_t)(1), (uint16_t)1, 1, (uint8_t)8, 0);  // #27
    SetMaskNorm();  // #27
    ResetMask();  // #27
    PipeBarrier<PIPE_ALL>();  // #28
    const Tensor<float, Position::UB> floats((uint64_t)(72704));  // #29
    const Tensor<int64_t, Position::UB> integers((uint64_t)(74496));  // #30
    const Tensor<uint8_t, Position::UB> packed((uint64_t)(79104));  // #31
    const Tensor<int32_t, Position::UB> state((uint64_t)(79296));  // #32
    const int64_t texels = texture_elements / 3LL;  // #33
    const GMTensor<float> features = sf[(view * (13 * pitch))];  // #34
    const GMTensor<int64_t> metadata = si[(view * (5 * pitch))];  // #35
    const GMTensor<uint8_t> output = rgb[(view * rgb_pitch)];  // #36
    const GMTensor<int32_t> flags = status[(view * (blocks * 8))];  // #37
    for (int32_t group = idiv_1; ((workers) > 0 ? group < blocks : group > blocks); group += workers) {  // #1472
        const int32_t first = group * 64;  // #38
        const int32_t valid = Min(pixels - first, 64);  // #39 #40
        const Tensor<float, Position::UB> view_1 = floats;  // #42
        const GMTensor<float> view_2 = sf[((view * (13 * pitch)) + first)];  // #44
        const int32_t sub_36 = (pitch * 4) - 256;  // #1480 #1481
        gm_to_ub_pad(view_1, view_2, 4, 256, sub_36, 0);  // #45
        const GMTensor<float> view_3 = sf[(((view * (13 * pitch)) + (pitch * 4)) + first)];  // #47
        gm_to_ub_pad(uv, view_3, 6, 256, sub_36, 0);  // #48
        const GMTensor<int64_t> view_4 = si[((view * (5 * pitch)) + first)];  // #50
        gm_to_ub_pad(info, view_4, 5, 512, (pitch * 8) - 512, 0);  // #1494 #1495 #51
        PipeBarrier<PIPE_ALL>();  // #52
        for (int32_t lane = 0; lane < 64; lane += 1) {  // #1040
            const bool cmp = (first + lane) < pixels;  // #57 #58
            bool choice_state = false;  // #1008
            if (cmp) {  // #65
                choice_state = info.load(lane + 64) != 0LL;  // #60 #61 #62 #1009
            } else {
                choice_state = false;  // #1010
            }
            const bool choice = (bool)(choice_state);  // #1011
            int64_t height_2_state = 0LL;  // #1012
            int64_t index_2_state = 0LL;  // #1013
            int64_t last_2_state = 0LL;  // #1014
            int64_t width_2_state = 0LL;  // #1015
            if (choice) {  // #93
                const int64_t slot = info.load(lane);  // #67
                const int64_t index_1 = slot * mip_stride;  // #68
                int64_t width_1_state = 0LL;  // #1016
                if (cache_ready) {  // #75
                    width_1_state = widths.load(index_1);  // #70 #1017
                } else {
                    width_1_state = mip_widths.load(index_1);  // #72 #1018
                }
                const int64_t width_1 = (int64_t)(width_1_state);  // #1019
                int64_t height_1_state = 0LL;  // #1020
                if (cache_ready) {  // #82
                    height_1_state = heights.load(index_1);  // #77 #1021
                } else {
                    height_1_state = mip_heights.load(index_1);  // #79 #1022
                }
                const int64_t height_1 = (int64_t)(height_1_state);  // #1023
                int64_t value_6_state = 0LL;  // #1024
                if (cache_ready) {  // #89
                    value_6_state = levels.load(slot);  // #84 #1025
                } else {
                    value_6_state = level_counts.load(slot);  // #86 #1026
                }
                const int64_t value_6 = (int64_t)(value_6_state);  // #1027
                const int64_t last_1 = value_6 - 1LL;  // #90
                height_2_state = height_1;  // #1028
                index_2_state = index_1;  // #1029
                last_2_state = last_1;  // #1030
                width_2_state = width_1;  // #1031
            } else {
                height_2_state = 1LL;  // #1032
                index_2_state = 0LL;  // #1033
                last_2_state = 0LL;  // #1034
                width_2_state = 1LL;  // #1035
            }
            const int64_t height_2 = (int64_t)(height_2_state);  // #1036
            const int64_t index_2 = (int64_t)(index_2_state);  // #1037
            const int64_t last_2 = (int64_t)(last_2_state);  // #1038
            const int64_t width_2 = (int64_t)(width_2_state);  // #1039
            bases.store(lane, (int64_t)(index_2));  // #95
            bases.store(lane + 64, (int64_t)(last_2));  // #97 #98
            sizes.store(lane, (float)((float)(width_2)));  // #99 #101
            sizes.store(lane + 64, (float)((float)(height_2)));  // #104 #102 #105
        }
        PipeBarrier<PIPE_ALL>();  // #108
        const Tensor<float, Position::UB> view_5 = footprints;  // #109
        const Tensor<float, Position::UB> view_6 = work;  // #110
        const Tensor<float, Position::UB> view_7 = work[64];  // #111
        const Tensor<float, Position::UB> view_8 = uv[128];  // #112
        const Tensor<float, Position::UB> view_9 = uv;  // #113
        SetMaskCount();  // #114
        SetVectorMask(64);  // #114
        vsub(view_6.ptr(), view_8.ptr(), view_9.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #114
        SetMaskNorm();  // #114
        ResetMask();  // #114
        const Tensor<float, Position::UB> view_10 = uv[192];  // #115
        const Tensor<float, Position::UB> view_11 = uv[64];  // #116
        PipeBarrier<PIPE_V>();  // c220: V-V hazard #117
        SetMaskCount();  // #117
        SetVectorMask(64);  // #117
        vsub(view_7.ptr(), view_10.ptr(), view_11.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #117
        SetMaskNorm();  // #117
        ResetMask();  // #117
        PipeBarrier<PIPE_V>();  // #118
        const Tensor<float, Position::UB> view_12 = sizes;  // #119
        SetMaskCount();  // #120
        SetVectorMask(64);  // #120
        vmul(view_6.ptr(), view_6.ptr(), view_12.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #120
        SetMaskNorm();  // #120
        ResetMask();  // #120
        const Tensor<float, Position::UB> view_13 = sizes[64];  // #121
        PipeBarrier<PIPE_V>();  // c220: V-V hazard #122
        SetMaskCount();  // #122
        SetVectorMask(64);  // #122
        vmul(view_7.ptr(), view_7.ptr(), view_13.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #122
        SetMaskNorm();  // #122
        ResetMask();  // #122
        PipeBarrier<PIPE_V>();  // #123
        SetMaskCount();  // #124
        SetVectorMask(64);  // #124
        vmul(view_6.ptr(), view_6.ptr(), view_6.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #124
        SetMaskNorm();  // #124
        ResetMask();  // #124
        PipeBarrier<PIPE_V>();  // c220: V-V hazard #125
        SetMaskCount();  // #125
        SetVectorMask(64);  // #125
        vmul(view_7.ptr(), view_7.ptr(), view_7.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #125
        SetMaskNorm();  // #125
        ResetMask();  // #125
        PipeBarrier<PIPE_V>();  // #126
        SetMaskCount();  // #127
        SetVectorMask(64);  // #127
        vadd(view_5.ptr(), view_6.ptr(), view_7.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #127
        SetMaskNorm();  // #127
        ResetMask();  // #127
        PipeBarrier<PIPE_V>();  // #128
        SetMaskCount();  // #129
        SetVectorMask(64);  // #129
        vsqrt(view_5.ptr(), view_5.ptr(), (uint8_t)(1), (uint16_t)1, (uint16_t)1, (uint8_t)0, (uint8_t)0);  // #129
        SetMaskNorm();  // #129
        ResetMask();  // #129
        PipeBarrier<PIPE_V>();  // #130
        const Tensor<float, Position::UB> view_14 = footprints[64];  // #131
        const Tensor<float, Position::UB> view_15 = work;  // #132
        const Tensor<float, Position::UB> view_16 = work[64];  // #133
        const Tensor<float, Position::UB> view_17 = uv[256];  // #134
        const Tensor<float, Position::UB> view_18 = uv;  // #135
        SetMaskCount();  // #136
        SetVectorMask(64);  // #136
        vsub(view_15.ptr(), view_17.ptr(), view_18.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #136
        SetMaskNorm();  // #136
        ResetMask();  // #136
        const Tensor<float, Position::UB> view_19 = uv[320];  // #137
        const Tensor<float, Position::UB> view_20 = uv[64];  // #138
        PipeBarrier<PIPE_V>();  // c220: V-V hazard #139
        SetMaskCount();  // #139
        SetVectorMask(64);  // #139
        vsub(view_16.ptr(), view_19.ptr(), view_20.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #139
        SetMaskNorm();  // #139
        ResetMask();  // #139
        PipeBarrier<PIPE_V>();  // #140
        const Tensor<float, Position::UB> view_21 = sizes;  // #141
        SetMaskCount();  // #142
        SetVectorMask(64);  // #142
        vmul(view_15.ptr(), view_15.ptr(), view_21.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #142
        SetMaskNorm();  // #142
        ResetMask();  // #142
        const Tensor<float, Position::UB> view_22 = sizes[64];  // #143
        PipeBarrier<PIPE_V>();  // c220: V-V hazard #144
        SetMaskCount();  // #144
        SetVectorMask(64);  // #144
        vmul(view_16.ptr(), view_16.ptr(), view_22.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #144
        SetMaskNorm();  // #144
        ResetMask();  // #144
        PipeBarrier<PIPE_V>();  // #145
        SetMaskCount();  // #146
        SetVectorMask(64);  // #146
        vmul(view_15.ptr(), view_15.ptr(), view_15.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #146
        SetMaskNorm();  // #146
        ResetMask();  // #146
        PipeBarrier<PIPE_V>();  // c220: V-V hazard #147
        SetMaskCount();  // #147
        SetVectorMask(64);  // #147
        vmul(view_16.ptr(), view_16.ptr(), view_16.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #147
        SetMaskNorm();  // #147
        ResetMask();  // #147
        PipeBarrier<PIPE_V>();  // #148
        SetMaskCount();  // #149
        SetVectorMask(64);  // #149
        vadd(view_14.ptr(), view_15.ptr(), view_16.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #149
        SetMaskNorm();  // #149
        ResetMask();  // #149
        PipeBarrier<PIPE_V>();  // #150
        SetMaskCount();  // #151
        SetVectorMask(64);  // #151
        vsqrt(view_14.ptr(), view_14.ptr(), (uint8_t)(1), (uint16_t)1, (uint16_t)1, (uint8_t)0, (uint8_t)0);  // #151
        SetMaskNorm();  // #151
        ResetMask();  // #151
        PipeBarrier<PIPE_V>();  // #152
        PipeBarrier<PIPE_ALL>();  // #153
        for (int32_t lane_1 = 0; lane_1 < 64; lane_1 += 1) {  // #1057
            const float rho_x = footprints.load(lane_1);  // #155
            const float rho_y = footprints.load(lane_1 + 64);  // #157 #158
            const bool cmp_2 = rho_x != rho_x;  // #159
            bool choice_1_state = false;  // #1041
            if (cmp_2) {  // #163
                choice_1_state = true;  // #1042
            } else {
                choice_1_state = rho_y > rho_x;  // #160 #1043
            }
            const bool choice_1 = (bool)(choice_1_state);  // #1044
            float rho_state = 0.0f;  // #1045
            if (choice_1) {  // #166
                rho_state = rho_y;  // #1046
            } else {
                rho_state = rho_x;  // #1047
            }
            const float rho = (float)(rho_state);  // #1048
            const bool cmp_4 = rho != rho;  // #167
            float rho_2_state = 0.0f;  // #1049
            if (cmp_4) {  // #174
                rho_2_state = 1.0f;  // #1050
            } else {
                const bool cmp_5 = rho > 3.4028234663852886e+38f;  // #168
                float rho_1_state = 0.0f;  // #1051
                if (cmp_5) {  // #171
                    rho_1_state = 1000000.0f;  // #1052
                } else {
                    rho_1_state = rho;  // #1053
                }
                rho_2_state = (float)(rho_1_state);  // #1054 #1055
            }
            const float rho_2 = (float)(rho_2_state);  // #1056
            lod.store(lane_1, (float)(max((float)(rho_2), (float)(1.0f))));  // #175 #177
        }
        PipeBarrier<PIPE_ALL>();  // #180
        SetMaskCount();  // #181
        SetVectorMask(64);  // #181
        vln(lod.ptr(), lod.ptr(), (uint8_t)(1), (uint16_t)1, (uint16_t)1, (uint8_t)0, (uint8_t)0);  // #181
        SetMaskNorm();  // #181
        ResetMask();  // #181
        PipeBarrier<PIPE_V>();  // #182
        SetMaskCount();  // #183
        SetVectorMask(64);  // #183
        vdiv(lod.ptr(), lod.ptr(), ln2.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #183
        SetMaskNorm();  // #183
        ResetMask();  // #183
        PipeBarrier<PIPE_ALL>();  // #184
        for (int32_t lane_2 = 0; lane_2 < 64; lane_2 += 1) {  // #1142
            const int64_t last_3 = bases.load(lane_2 + 64);  // #186 #187
            const float selected = min((float)(max((float)(lod.load(lane_2)), (float)(0.0f))), (float)((float)(last_3)));  // #189 #190 #191 #192
            const int64_t lo = (int64_t)(selected);  // #193
            const int64_t hi = Min(lo + 1LL, last_3);  // #194 #195
            floats.store(lane_2 + 384, (float)(selected - (float)(lo)));  // #199 #196 #197 #200
            const bool wrap = info.load(lane_2 + 128) == 0LL;  // #202 #203 #204
            const float uv0 = uv.load(lane_2);  // #206
            const float out = min((float)(max((float)(uv0), (float)(0.0f))), (float)(1.0f));  // #207 #208
            float out_2_state = 0.0f;  // #1058
            if (wrap) {  // #229
                const float residual = uv0 - uv0;  // #209
                const bool cmp_6 = uv0 > -8388608.0f;  // #210
                bool choice_2_state = false;  // #1059
                if (cmp_6) {  // #214
                    choice_2_state = uv0 < 8388608.0f;  // #211 #1060
                } else {
                    choice_2_state = false;  // #1061
                }
                const bool choice_2 = (bool)(choice_2_state);  // #1062
                float out_1_state = 0.0f;  // #1063
                if (choice_2) {  // #226
                    const int32_t i = (int32_t)(uv0);  // #215
                    const bool cmp_8 = (float)(i) > uv0;  // #216 #217
                    int32_t i_2_state = 0;  // #1064
                    if (cmp_8) {  // #221
                        i_2_state = i - 1;  // #218 #1065
                    } else {
                        i_2_state = i;  // #1066
                    }
                    const int32_t i_2 = (int32_t)(i_2_state);  // #1067
                    out_1_state = uv0 - (float)(i_2);  // #222 #223 #1068
                } else {
                    out_1_state = residual;  // #1069
                }
                out_2_state = (float)(out_1_state);  // #1070 #1071
            } else {
                out_2_state = out;  // #1072
            }
            const float out_2 = (float)(out_2_state);  // #1073
            floats.store(lane_2 + 256, (float)(out_2));  // #231 #232
            const float uv0_1 = uv.load(lane_2 + 64);  // #234 #235
            const float out_3 = min((float)(max((float)(uv0_1), (float)(0.0f))), (float)(1.0f));  // #236 #237
            float out_5_state = 0.0f;  // #1074
            if (wrap) {  // #258
                const float residual_2 = uv0_1 - uv0_1;  // #238
                const bool cmp_9 = uv0_1 > -8388608.0f;  // #239
                bool choice_3_state = false;  // #1075
                if (cmp_9) {  // #243
                    choice_3_state = uv0_1 < 8388608.0f;  // #240 #1076
                } else {
                    choice_3_state = false;  // #1077
                }
                const bool choice_3 = (bool)(choice_3_state);  // #1078
                float out_4_state = 0.0f;  // #1079
                if (choice_3) {  // #255
                    const int32_t i_3 = (int32_t)(uv0_1);  // #244
                    const bool cmp_11 = (float)(i_3) > uv0_1;  // #245 #246
                    int32_t i_5_state = 0;  // #1080
                    if (cmp_11) {  // #250
                        i_5_state = i_3 - 1;  // #247 #1081
                    } else {
                        i_5_state = i_3;  // #1082
                    }
                    const int32_t i_5 = (int32_t)(i_5_state);  // #1083
                    out_4_state = uv0_1 - (float)(i_5);  // #251 #252 #1084
                } else {
                    out_4_state = residual_2;  // #1085
                }
                out_5_state = (float)(out_4_state);  // #1086 #1087
            } else {
                out_5_state = out_3;  // #1088
            }
            const float out_5 = (float)(out_5_state);  // #1089
            floats.store(lane_2 + 320, (float)(out_5));  // #260 #261
            const int64_t base = bases.load(lane_2);  // #263
            const bool cmp_12 = (first + lane_2) < pixels;  // #264 #265
            bool textured_state = false;  // #1090
            if (cmp_12) {  // #272
                textured_state = info.load(lane_2 + 64) != 0LL;  // #267 #268 #269 #1091
            } else {
                textured_state = cmp_12;  // #1092
            }
            const bool textured = (bool)(textured_state);  // #1093
            int64_t height_5_state = 0LL;  // #1094
            int64_t offset_2_state = 0LL;  // #1095
            int64_t width_5_state = 0LL;  // #1096
            if (textured) {  // #300
                const int64_t mip = base + lo;  // #276
                int64_t width_4_state = 0LL;  // #1097
                if (cache_ready) {  // #283
                    width_4_state = widths.load(mip);  // #278 #1098
                } else {
                    width_4_state = mip_widths.load(mip);  // #280 #1099
                }
                const int64_t width_4 = (int64_t)(width_4_state);  // #1100
                int64_t height_4_state = 0LL;  // #1101
                if (cache_ready) {  // #290
                    height_4_state = heights.load(mip);  // #285 #1102
                } else {
                    height_4_state = mip_heights.load(mip);  // #287 #1103
                }
                const int64_t height_4 = (int64_t)(height_4_state);  // #1104
                int64_t offset_1_state = 0LL;  // #1105
                if (cache_ready) {  // #297
                    offset_1_state = offsets.load(mip);  // #292 #1106
                } else {
                    offset_1_state = mip_offsets.load(mip);  // #294 #1107
                }
                const int64_t offset_1 = (int64_t)(offset_1_state);  // #1108
                height_5_state = height_4;  // #1109
                offset_2_state = offset_1;  // #1110
                width_5_state = width_4;  // #1111
            } else {
                height_5_state = 1LL;  // #1112
                offset_2_state = 0LL;  // #1113
                width_5_state = 1LL;  // #1114
            }
            const int64_t height_5 = (int64_t)(height_5_state);  // #1115
            const int64_t offset_2 = (int64_t)(offset_2_state);  // #1116
            const int64_t width_5 = (int64_t)(width_5_state);  // #1117
            integers.store(lane_2, (int64_t)(height_5));  // #302
            integers.store(lane_2 + 64, (int64_t)(width_5));  // #304 #305
            integers.store(lane_2 + 128, (int64_t)(offset_2));  // #307 #308
            int64_t height_8_state = 0LL;  // #1118
            int64_t offset_5_state = 0LL;  // #1119
            int64_t width_8_state = 0LL;  // #1120
            if (textured) {  // #336
                const int64_t mip_1 = base + hi;  // #312
                int64_t width_7_state = 0LL;  // #1121
                if (cache_ready) {  // #319
                    width_7_state = widths.load(mip_1);  // #314 #1122
                } else {
                    width_7_state = mip_widths.load(mip_1);  // #316 #1123
                }
                const int64_t width_7 = (int64_t)(width_7_state);  // #1124
                int64_t height_7_state = 0LL;  // #1125
                if (cache_ready) {  // #326
                    height_7_state = heights.load(mip_1);  // #321 #1126
                } else {
                    height_7_state = mip_heights.load(mip_1);  // #323 #1127
                }
                const int64_t height_7 = (int64_t)(height_7_state);  // #1128
                int64_t offset_4_state = 0LL;  // #1129
                if (cache_ready) {  // #333
                    offset_4_state = offsets.load(mip_1);  // #328 #1130
                } else {
                    offset_4_state = mip_offsets.load(mip_1);  // #330 #1131
                }
                const int64_t offset_4 = (int64_t)(offset_4_state);  // #1132
                height_8_state = height_7;  // #1133
                offset_5_state = offset_4;  // #1134
                width_8_state = width_7;  // #1135
            } else {
                height_8_state = 1LL;  // #1136
                offset_5_state = 0LL;  // #1137
                width_8_state = 1LL;  // #1138
            }
            const int64_t height_8 = (int64_t)(height_8_state);  // #1139
            const int64_t offset_5 = (int64_t)(offset_5_state);  // #1140
            const int64_t width_8 = (int64_t)(width_8_state);  // #1141
            const int32_t add_17 = lane_2 + 192;  // #338
            integers.store(add_17, (int64_t)(height_8));  // #339
            integers.store(lane_2 + 256, (int64_t)(width_8));  // #341 #342
            integers.store(lane_2 + 320, (int64_t)(offset_5));  // #344 #345
            integers.store(lane_2 + 384, (int64_t)((int64_t)(wrap)));  // #348 #346 #349
            integers.store(lane_2 + 448, (int64_t)((int64_t)(textured)));  // #352 #350 #353
            const bool active = info.load(add_17) != 0LL;  // #356 #357
            integers.store(lane_2 + 512, (int64_t)((int64_t)(active)));  // #360 #358 #361
        }
        PipeBarrier<PIPE_ALL>();  // #364
        SetMaskCount();  // #365
        SetVectorMask(8);  // #365
        vector_dup(state.ptr(), (int32_t)(0), (uint8_t)(1), (uint16_t)1, 1, (uint8_t)8, 0);  // #365
        SetMaskNorm();  // #365
        ResetMask();  // #365
        PipeBarrier<PIPE_ALL>();  // #366
        int32_t invalid_texture_4_state = 0;  // #1143
        for (int32_t lane_3 = 0; lane_3 < valid; lane_3 += 1) {  // #1470
            const int32_t invalid_texture_carry = (int32_t)(invalid_texture_4_state);  // #1144
            const float red = floats.load(lane_3);  // #368
            const float green = floats.load(64 + lane_3);  // #370 #371
            const float blue = floats.load(128 + lane_3);  // #373 #374
            const bool cmp_14 = integers.load(448 + lane_3) != 0LL;  // #376 #377 #378
            float blue_10_state = 0.0f;  // #1145
            float green_10_state = 0.0f;  // #1146
            int32_t invalid_texture_3_state = 0;  // #1147
            float red_10_state = 0.0f;  // #1148
            if (cmp_14) {  // #903
                const float u = floats.load(256 + lane_3);  // #380 #381
                const float v = floats.load(320 + lane_3);  // #383 #384
                const float weight = floats.load(384 + lane_3);  // #386 #387
                const bool wrap_1 = integers.load(384 + lane_3) != 0LL;  // #389 #390 #391
                const int64_t load_7 = integers.load(64 + lane_3);  // #393 #394
                const int64_t load_8 = integers.load(lane_3);  // #396
                const int64_t load_9 = integers.load(128 + lane_3);  // #398 #399
                const float red_1 = (float)(0.0f);  // #400
                const float green_1 = (float)(0.0f);  // #401
                const float blue_1 = (float)(0.0f);  // #402
                const bool cmp_15 = u >= 0.0f;  // #403
                bool choice_13_state = false;  // #1149
                if (cmp_15) {  // #444
                    const bool cmp_16 = u <= 1.0f;  // #404
                    bool choice_12_state = false;  // #1150
                    if (cmp_16) {  // #441
                        const bool cmp_17 = v >= 0.0f;  // #405
                        bool choice_11_state = false;  // #1151
                        if (cmp_17) {  // #438
                            const bool cmp_18 = v <= 1.0f;  // #406
                            bool choice_10_state = false;  // #1152
                            if (cmp_18) {  // #435
                                const bool cmp_19 = load_7 > 0LL;  // #407
                                bool choice_9_state = false;  // #1153
                                if (cmp_19) {  // #432
                                    const bool cmp_20 = load_8 > 0LL;  // #408
                                    bool choice_8_state = false;  // #1154
                                    if (cmp_20) {  // #429
                                        const bool cmp_21 = load_7 < 2147483648LL;  // #409
                                        bool choice_7_state = false;  // #1155
                                        if (cmp_21) {  // #426
                                            const bool cmp_22 = load_8 < 2147483648LL;  // #410
                                            bool choice_6_state = false;  // #1156
                                            if (cmp_22) {  // #423
                                                const bool cmp_23 = (load_7 * load_8) < 2147483648LL;  // #411 #412
                                                bool choice_5_state = false;  // #1157
                                                if (cmp_23) {  // #420
                                                    const bool cmp_24 = load_9 >= 0LL;  // #413
                                                    bool choice_4_state = false;  // #1158
                                                    if (cmp_24) {  // #417
                                                        choice_4_state = load_9 < texels;  // #414 #1159
                                                    } else {
                                                        choice_4_state = false;  // #1160
                                                    }
                                                    choice_5_state = (bool)(choice_4_state);  // #1161 #1162
                                                } else {
                                                    choice_5_state = false;  // #1163
                                                }
                                                choice_6_state = (bool)(choice_5_state);  // #1164 #1165
                                            } else {
                                                choice_6_state = false;  // #1166
                                            }
                                            choice_7_state = (bool)(choice_6_state);  // #1167 #1168
                                        } else {
                                            choice_7_state = false;  // #1169
                                        }
                                        choice_8_state = (bool)(choice_7_state);  // #1170 #1171
                                    } else {
                                        choice_8_state = false;  // #1172
                                    }
                                    choice_9_state = (bool)(choice_8_state);  // #1173 #1174
                                } else {
                                    choice_9_state = false;  // #1175
                                }
                                choice_10_state = (bool)(choice_9_state);  // #1176 #1177
                            } else {
                                choice_10_state = false;  // #1178
                            }
                            choice_11_state = (bool)(choice_10_state);  // #1179 #1180
                        } else {
                            choice_11_state = false;  // #1181
                        }
                        choice_12_state = (bool)(choice_11_state);  // #1182 #1183
                    } else {
                        choice_12_state = false;  // #1184
                    }
                    choice_13_state = (bool)(choice_12_state);  // #1185 #1186
                } else {
                    choice_13_state = false;  // #1187
                }
                const bool choice_13 = (bool)(choice_13_state);  // #1188
                float blue_4_state = 0.0f;  // #1189
                float green_4_state = 0.0f;  // #1190
                int32_t invalid_1_state = 0;  // #1191
                float red_4_state = 0.0f;  // #1192
                if (choice_13) {  // #634
                    const float x = (u * (float)(load_7)) - 0.5f;  // #445 #446 #447
                    const float y = (v * (float)(load_8)) - 0.5f;  // #448 #449 #450
                    const int64_t truncated = (int64_t)(x);  // #451
                    const bool cmp_26 = (float)(truncated) > x;  // #452 #453
                    int64_t x0_state = 0LL;  // #1193
                    if (cmp_26) {  // #457
                        x0_state = truncated - 1LL;  // #454 #1194
                    } else {
                        x0_state = truncated;  // #1195
                    }
                    const int64_t x0 = (int64_t)(x0_state);  // #1196
                    const int64_t truncated_2 = (int64_t)(y);  // #458
                    const bool cmp_27 = (float)(truncated_2) > y;  // #459 #460
                    int64_t y0_state = 0LL;  // #1197
                    if (cmp_27) {  // #464
                        y0_state = truncated_2 - 1LL;  // #461 #1198
                    } else {
                        y0_state = truncated_2;  // #1199
                    }
                    const int64_t y0_ = (int64_t)(y0_state);  // #1200
                    const float ax = x - (float)(x0);  // #465 #466
                    const float ay = y - (float)(y0_);  // #467 #468
                    const int64_t sub_7 = load_7 - 1LL;  // #470
                    const int64_t result = Min(Max(x0, 0LL), sub_7);  // #469 #471
                    int64_t xa_state = 0LL;  // #1201
                    if (wrap_1) {  // #484
                        const bool cmp_28 = x0 < 0LL;  // #472
                        int64_t result_4_state = 0LL;  // #1202
                        if (cmp_28) {  // #481
                            result_4_state = x0 + load_7;  // #473 #1203
                        } else {
                            const bool cmp_29 = x0 >= load_7;  // #474
                            int64_t result_3_state = 0LL;  // #1204
                            if (cmp_29) {  // #478
                                result_3_state = x0 - load_7;  // #475 #1205
                            } else {
                                result_3_state = x0;  // #1206
                            }
                            result_4_state = (int64_t)(result_3_state);  // #1207 #1208
                        }
                        xa_state = (int64_t)(result_4_state);  // #1209 #1210
                    } else {
                        xa_state = result;  // #1211
                    }
                    const int64_t xa = (int64_t)(xa_state);  // #1212
                    const int64_t add_33 = x0 + 1LL;  // #485
                    const int64_t result_5 = Min(Max(add_33, 0LL), sub_7);  // #486 #488
                    int64_t xb_state = 0LL;  // #1213
                    if (wrap_1) {  // #501
                        const bool cmp_30 = add_33 < 0LL;  // #489
                        int64_t result_9_state = 0LL;  // #1214
                        if (cmp_30) {  // #498
                            result_9_state = add_33 + load_7;  // #490 #1215
                        } else {
                            const bool cmp_31 = add_33 >= load_7;  // #491
                            int64_t result_8_state = 0LL;  // #1216
                            if (cmp_31) {  // #495
                                result_8_state = add_33 - load_7;  // #492 #1217
                            } else {
                                result_8_state = add_33;  // #1218
                            }
                            result_9_state = (int64_t)(result_8_state);  // #1219 #1220
                        }
                        xb_state = (int64_t)(result_9_state);  // #1221 #1222
                    } else {
                        xb_state = result_5;  // #1223
                    }
                    const int64_t xb = (int64_t)(xb_state);  // #1224
                    const int64_t sub_9 = load_8 - 1LL;  // #503
                    const int64_t result_10 = Min(Max(y0_, 0LL), sub_9);  // #502 #504
                    int64_t ya_state = 0LL;  // #1225
                    if (wrap_1) {  // #517
                        const bool cmp_32 = y0_ < 0LL;  // #505
                        int64_t result_14_state = 0LL;  // #1226
                        if (cmp_32) {  // #514
                            result_14_state = y0_ + load_8;  // #506 #1227
                        } else {
                            const bool cmp_33 = y0_ >= load_8;  // #507
                            int64_t result_13_state = 0LL;  // #1228
                            if (cmp_33) {  // #511
                                result_13_state = y0_ - load_8;  // #508 #1229
                            } else {
                                result_13_state = y0_;  // #1230
                            }
                            result_14_state = (int64_t)(result_13_state);  // #1231 #1232
                        }
                        ya_state = (int64_t)(result_14_state);  // #1233 #1234
                    } else {
                        ya_state = result_10;  // #1235
                    }
                    const int64_t ya = (int64_t)(ya_state);  // #1236
                    const int64_t add_34 = y0_ + 1LL;  // #518
                    const int64_t result_15 = Min(Max(add_34, 0LL), sub_9);  // #519 #521
                    int64_t yb_state = 0LL;  // #1237
                    if (wrap_1) {  // #534
                        const bool cmp_34 = add_34 < 0LL;  // #522
                        int64_t result_19_state = 0LL;  // #1238
                        if (cmp_34) {  // #531
                            result_19_state = add_34 + load_8;  // #523 #1239
                        } else {
                            const bool cmp_35 = add_34 >= load_8;  // #524
                            int64_t result_18_state = 0LL;  // #1240
                            if (cmp_35) {  // #528
                                result_18_state = add_34 - load_8;  // #525 #1241
                            } else {
                                result_18_state = add_34;  // #1242
                            }
                            result_19_state = (int64_t)(result_18_state);  // #1243 #1244
                        }
                        yb_state = (int64_t)(result_19_state);  // #1245 #1246
                    } else {
                        yb_state = result_15;  // #1247
                    }
                    const int64_t yb = (int64_t)(yb_state);  // #1248
                    const int64_t last_4 = (load_9 + (Max(ya, yb) * load_7)) + Max(xa, xb);  // #535 #536 #537 #538 #539
                    const bool cmp_36 = last_4 < texels;  // #540
                    float blue_3_state = 0.0f;  // #1249
                    float green_3_state = 0.0f;  // #1250
                    int32_t invalid_state = 0;  // #1251
                    float red_3_state = 0.0f;  // #1252
                    if (cmp_36) {  // #631
                        const int64_t add_36 = load_9 + (ya * load_7);  // #541 #542
                        const int64_t i00 = 3LL * (add_36 + xa);  // #543 #544
                        const int64_t i01 = 3LL * (add_36 + xb);  // #547 #548
                        const int64_t add_40 = load_9 + (yb * load_7);  // #549 #550
                        const int64_t i10 = 3LL * (add_40 + xa);  // #551 #552
                        const int64_t i11 = 3LL * (add_40 + xb);  // #555 #556
                        const float p00 = atlas.load(i00);  // #559
                        const float p01 = atlas.load(i01);  // #562
                        const float p10 = atlas.load(i10);  // #565
                        const float p11 = atlas.load(i11);  // #568
                        const float red_2 = (((p00 * (1.0f - ax)) + (p01 * ax)) * (1.0f - ay)) + (((p10 * (1.0f - ax)) + (p11 * ax)) * ay);  // #569 #570 #571 #572 #573 #574 #575 #576 #577 #578 #579 #580
                        const float p00_1 = atlas.load(i00 + 1LL);  // #581 #583
                        const float p01_1 = atlas.load(i01 + 1LL);  // #584 #586
                        const float p10_1 = atlas.load(i10 + 1LL);  // #587 #589
                        const float p11_1 = atlas.load(i11 + 1LL);  // #590 #592
                        const float green_2 = (((p00_1 * (1.0f - ax)) + (p01_1 * ax)) * (1.0f - ay)) + (((p10_1 * (1.0f - ax)) + (p11_1 * ax)) * ay);  // #593 #594 #595 #596 #597 #598 #599 #600 #601 #602 #603 #604
                        const float p00_2 = atlas.load(i00 + 2LL);  // #605 #607
                        const float p01_2 = atlas.load(i01 + 2LL);  // #608 #610
                        const float p10_2 = atlas.load(i10 + 2LL);  // #611 #613
                        const float p11_2 = atlas.load(i11 + 2LL);  // #614 #616
                        blue_3_state = (((p00_2 * (1.0f - ax)) + (p01_2 * ax)) * (1.0f - ay)) + (((p10_2 * (1.0f - ax)) + (p11_2 * ax)) * ay);  // #617 #618 #619 #620 #621 #622 #623 #624 #625 #626 #627 #628 #1253
                        green_3_state = green_2;  // #1254
                        invalid_state = 0;  // #1255
                        red_3_state = red_2;  // #1256
                    } else {
                        blue_3_state = blue_1;  // #1257
                        green_3_state = green_1;  // #1258
                        invalid_state = 1;  // #1259
                        red_3_state = red_1;  // #1260
                    }
                    const float blue_3 = (float)(blue_3_state);  // #1261
                    const float green_3 = (float)(green_3_state);  // #1262
                    const int32_t invalid = (int32_t)(invalid_state);  // #1263
                    const float red_3 = (float)(red_3_state);  // #1264
                    blue_4_state = blue_3;  // #1265
                    green_4_state = green_3;  // #1266
                    invalid_1_state = invalid;  // #1267
                    red_4_state = red_3;  // #1268
                } else {
                    blue_4_state = blue_1;  // #1269
                    green_4_state = green_1;  // #1270
                    invalid_1_state = 1;  // #1271
                    red_4_state = red_1;  // #1272
                }
                const float blue_4 = (float)(blue_4_state);  // #1273
                const float green_4 = (float)(green_4_state);  // #1274
                const int32_t invalid_1 = (int32_t)(invalid_1_state);  // #1275
                const float red_4 = (float)(red_4_state);  // #1276
                const int32_t invalid_texture = Max(invalid_texture_carry, invalid_1);  // #635
                const float high_r = (float)(0.0f);  // #636
                const float high_g = (float)(0.0f);  // #637
                const float high_b = (float)(0.0f);  // #638
                const bool cmp_37 = weight != 0.0f;  // #639
                float high_b_1_state = 0.0f;  // #1277
                float high_g_1_state = 0.0f;  // #1278
                float high_r_1_state = 0.0f;  // #1279
                int32_t invalid_texture_2_state = 0;  // #1280
                if (cmp_37) {  // #887
                    const int64_t load_10 = integers.load(256 + lane_3);  // #641 #642
                    const int64_t load_11 = integers.load(192 + lane_3);  // #644 #645
                    const int64_t load_12 = integers.load(320 + lane_3);  // #647 #648
                    const float red_5 = (float)(0.0f);  // #649
                    const float green_5 = (float)(0.0f);  // #650
                    const float blue_5 = (float)(0.0f);  // #651
                    const bool cmp_38 = u >= 0.0f;  // #652
                    bool choice_23_state = false;  // #1281
                    if (cmp_38) {  // #693
                        const bool cmp_39 = u <= 1.0f;  // #653
                        bool choice_22_state = false;  // #1282
                        if (cmp_39) {  // #690
                            const bool cmp_40 = v >= 0.0f;  // #654
                            bool choice_21_state = false;  // #1283
                            if (cmp_40) {  // #687
                                const bool cmp_41 = v <= 1.0f;  // #655
                                bool choice_20_state = false;  // #1284
                                if (cmp_41) {  // #684
                                    const bool cmp_42 = load_10 > 0LL;  // #656
                                    bool choice_19_state = false;  // #1285
                                    if (cmp_42) {  // #681
                                        const bool cmp_43 = load_11 > 0LL;  // #657
                                        bool choice_18_state = false;  // #1286
                                        if (cmp_43) {  // #678
                                            const bool cmp_44 = load_10 < 2147483648LL;  // #658
                                            bool choice_17_state = false;  // #1287
                                            if (cmp_44) {  // #675
                                                const bool cmp_45 = load_11 < 2147483648LL;  // #659
                                                bool choice_16_state = false;  // #1288
                                                if (cmp_45) {  // #672
                                                    const bool cmp_46 = (load_10 * load_11) < 2147483648LL;  // #660 #661
                                                    bool choice_15_state = false;  // #1289
                                                    if (cmp_46) {  // #669
                                                        const bool cmp_47 = load_12 >= 0LL;  // #662
                                                        bool choice_14_state = false;  // #1290
                                                        if (cmp_47) {  // #666
                                                            choice_14_state = load_12 < texels;  // #663 #1291
                                                        } else {
                                                            choice_14_state = false;  // #1292
                                                        }
                                                        choice_15_state = (bool)(choice_14_state);  // #1293 #1294
                                                    } else {
                                                        choice_15_state = false;  // #1295
                                                    }
                                                    choice_16_state = (bool)(choice_15_state);  // #1296 #1297
                                                } else {
                                                    choice_16_state = false;  // #1298
                                                }
                                                choice_17_state = (bool)(choice_16_state);  // #1299 #1300
                                            } else {
                                                choice_17_state = false;  // #1301
                                            }
                                            choice_18_state = (bool)(choice_17_state);  // #1302 #1303
                                        } else {
                                            choice_18_state = false;  // #1304
                                        }
                                        choice_19_state = (bool)(choice_18_state);  // #1305 #1306
                                    } else {
                                        choice_19_state = false;  // #1307
                                    }
                                    choice_20_state = (bool)(choice_19_state);  // #1308 #1309
                                } else {
                                    choice_20_state = false;  // #1310
                                }
                                choice_21_state = (bool)(choice_20_state);  // #1311 #1312
                            } else {
                                choice_21_state = false;  // #1313
                            }
                            choice_22_state = (bool)(choice_21_state);  // #1314 #1315
                        } else {
                            choice_22_state = false;  // #1316
                        }
                        choice_23_state = (bool)(choice_22_state);  // #1317 #1318
                    } else {
                        choice_23_state = false;  // #1319
                    }
                    const bool choice_23 = (bool)(choice_23_state);  // #1320
                    float blue_8_state = 0.0f;  // #1321
                    float green_8_state = 0.0f;  // #1322
                    int32_t invalid_3_state = 0;  // #1323
                    float red_8_state = 0.0f;  // #1324
                    if (choice_23) {  // #883
                        const float x_1 = (u * (float)(load_10)) - 0.5f;  // #694 #695 #696
                        const float y_1 = (v * (float)(load_11)) - 0.5f;  // #697 #698 #699
                        const int64_t truncated_4 = (int64_t)(x_1);  // #700
                        const bool cmp_49 = (float)(truncated_4) > x_1;  // #701 #702
                        int64_t x0_1_state = 0LL;  // #1325
                        if (cmp_49) {  // #706
                            x0_1_state = truncated_4 - 1LL;  // #703 #1326
                        } else {
                            x0_1_state = truncated_4;  // #1327
                        }
                        const int64_t x0_1 = (int64_t)(x0_1_state);  // #1328
                        const int64_t truncated_6 = (int64_t)(y_1);  // #707
                        const bool cmp_50 = (float)(truncated_6) > y_1;  // #708 #709
                        int64_t y0_1_state = 0LL;  // #1329
                        if (cmp_50) {  // #713
                            y0_1_state = truncated_6 - 1LL;  // #710 #1330
                        } else {
                            y0_1_state = truncated_6;  // #1331
                        }
                        const int64_t y0_1 = (int64_t)(y0_1_state);  // #1332
                        const float ax_1 = x_1 - (float)(x0_1);  // #714 #715
                        const float ay_1 = y_1 - (float)(y0_1);  // #716 #717
                        const int64_t sub_20 = load_10 - 1LL;  // #719
                        const int64_t result_20 = Min(Max(x0_1, 0LL), sub_20);  // #718 #720
                        int64_t xa_1_state = 0LL;  // #1333
                        if (wrap_1) {  // #733
                            const bool cmp_51 = x0_1 < 0LL;  // #721
                            int64_t result_24_state = 0LL;  // #1334
                            if (cmp_51) {  // #730
                                result_24_state = x0_1 + load_10;  // #722 #1335
                            } else {
                                const bool cmp_52 = x0_1 >= load_10;  // #723
                                int64_t result_23_state = 0LL;  // #1336
                                if (cmp_52) {  // #727
                                    result_23_state = x0_1 - load_10;  // #724 #1337
                                } else {
                                    result_23_state = x0_1;  // #1338
                                }
                                result_24_state = (int64_t)(result_23_state);  // #1339 #1340
                            }
                            xa_1_state = (int64_t)(result_24_state);  // #1341 #1342
                        } else {
                            xa_1_state = result_20;  // #1343
                        }
                        const int64_t xa_1 = (int64_t)(xa_1_state);  // #1344
                        const int64_t add_65 = x0_1 + 1LL;  // #734
                        const int64_t result_25 = Min(Max(add_65, 0LL), sub_20);  // #735 #737
                        int64_t xb_1_state = 0LL;  // #1345
                        if (wrap_1) {  // #750
                            const bool cmp_53 = add_65 < 0LL;  // #738
                            int64_t result_29_state = 0LL;  // #1346
                            if (cmp_53) {  // #747
                                result_29_state = add_65 + load_10;  // #739 #1347
                            } else {
                                const bool cmp_54 = add_65 >= load_10;  // #740
                                int64_t result_28_state = 0LL;  // #1348
                                if (cmp_54) {  // #744
                                    result_28_state = add_65 - load_10;  // #741 #1349
                                } else {
                                    result_28_state = add_65;  // #1350
                                }
                                result_29_state = (int64_t)(result_28_state);  // #1351 #1352
                            }
                            xb_1_state = (int64_t)(result_29_state);  // #1353 #1354
                        } else {
                            xb_1_state = result_25;  // #1355
                        }
                        const int64_t xb_1 = (int64_t)(xb_1_state);  // #1356
                        const int64_t sub_22 = load_11 - 1LL;  // #752
                        const int64_t result_30 = Min(Max(y0_1, 0LL), sub_22);  // #751 #753
                        int64_t ya_1_state = 0LL;  // #1357
                        if (wrap_1) {  // #766
                            const bool cmp_55 = y0_1 < 0LL;  // #754
                            int64_t result_34_state = 0LL;  // #1358
                            if (cmp_55) {  // #763
                                result_34_state = y0_1 + load_11;  // #755 #1359
                            } else {
                                const bool cmp_56 = y0_1 >= load_11;  // #756
                                int64_t result_33_state = 0LL;  // #1360
                                if (cmp_56) {  // #760
                                    result_33_state = y0_1 - load_11;  // #757 #1361
                                } else {
                                    result_33_state = y0_1;  // #1362
                                }
                                result_34_state = (int64_t)(result_33_state);  // #1363 #1364
                            }
                            ya_1_state = (int64_t)(result_34_state);  // #1365 #1366
                        } else {
                            ya_1_state = result_30;  // #1367
                        }
                        const int64_t ya_1 = (int64_t)(ya_1_state);  // #1368
                        const int64_t add_66 = y0_1 + 1LL;  // #767
                        const int64_t result_35 = Min(Max(add_66, 0LL), sub_22);  // #768 #770
                        int64_t yb_1_state = 0LL;  // #1369
                        if (wrap_1) {  // #783
                            const bool cmp_57 = add_66 < 0LL;  // #771
                            int64_t result_39_state = 0LL;  // #1370
                            if (cmp_57) {  // #780
                                result_39_state = add_66 + load_11;  // #772 #1371
                            } else {
                                const bool cmp_58 = add_66 >= load_11;  // #773
                                int64_t result_38_state = 0LL;  // #1372
                                if (cmp_58) {  // #777
                                    result_38_state = add_66 - load_11;  // #774 #1373
                                } else {
                                    result_38_state = add_66;  // #1374
                                }
                                result_39_state = (int64_t)(result_38_state);  // #1375 #1376
                            }
                            yb_1_state = (int64_t)(result_39_state);  // #1377 #1378
                        } else {
                            yb_1_state = result_35;  // #1379
                        }
                        const int64_t yb_1 = (int64_t)(yb_1_state);  // #1380
                        const int64_t last_5 = (load_12 + (Max(ya_1, yb_1) * load_10)) + Max(xa_1, xb_1);  // #784 #785 #786 #787 #788
                        const bool cmp_59 = last_5 < texels;  // #789
                        float blue_7_state = 0.0f;  // #1381
                        float green_7_state = 0.0f;  // #1382
                        int32_t invalid_2_state = 0;  // #1383
                        float red_7_state = 0.0f;  // #1384
                        if (cmp_59) {  // #880
                            const int64_t add_68 = load_12 + (ya_1 * load_10);  // #790 #791
                            const int64_t i00_1 = 3LL * (add_68 + xa_1);  // #792 #793
                            const int64_t i01_1 = 3LL * (add_68 + xb_1);  // #796 #797
                            const int64_t add_72 = load_12 + (yb_1 * load_10);  // #798 #799
                            const int64_t i10_1 = 3LL * (add_72 + xa_1);  // #800 #801
                            const int64_t i11_1 = 3LL * (add_72 + xb_1);  // #804 #805
                            const float p00_3 = atlas.load(i00_1);  // #808
                            const float p01_3 = atlas.load(i01_1);  // #811
                            const float p10_3 = atlas.load(i10_1);  // #814
                            const float p11_3 = atlas.load(i11_1);  // #817
                            const float red_6 = (((p00_3 * (1.0f - ax_1)) + (p01_3 * ax_1)) * (1.0f - ay_1)) + (((p10_3 * (1.0f - ax_1)) + (p11_3 * ax_1)) * ay_1);  // #818 #819 #820 #821 #822 #823 #824 #825 #826 #827 #828 #829
                            const float p00_4 = atlas.load(i00_1 + 1LL);  // #830 #832
                            const float p01_4 = atlas.load(i01_1 + 1LL);  // #833 #835
                            const float p10_4 = atlas.load(i10_1 + 1LL);  // #836 #838
                            const float p11_4 = atlas.load(i11_1 + 1LL);  // #839 #841
                            const float green_6 = (((p00_4 * (1.0f - ax_1)) + (p01_4 * ax_1)) * (1.0f - ay_1)) + (((p10_4 * (1.0f - ax_1)) + (p11_4 * ax_1)) * ay_1);  // #842 #843 #844 #845 #846 #847 #848 #849 #850 #851 #852 #853
                            const float p00_5 = atlas.load(i00_1 + 2LL);  // #854 #856
                            const float p01_5 = atlas.load(i01_1 + 2LL);  // #857 #859
                            const float p10_5 = atlas.load(i10_1 + 2LL);  // #860 #862
                            const float p11_5 = atlas.load(i11_1 + 2LL);  // #863 #865
                            blue_7_state = (((p00_5 * (1.0f - ax_1)) + (p01_5 * ax_1)) * (1.0f - ay_1)) + (((p10_5 * (1.0f - ax_1)) + (p11_5 * ax_1)) * ay_1);  // #866 #867 #868 #869 #870 #871 #872 #873 #874 #875 #876 #877 #1385
                            green_7_state = green_6;  // #1386
                            invalid_2_state = 0;  // #1387
                            red_7_state = red_6;  // #1388
                        } else {
                            blue_7_state = blue_5;  // #1389
                            green_7_state = green_5;  // #1390
                            invalid_2_state = 1;  // #1391
                            red_7_state = red_5;  // #1392
                        }
                        const float blue_7 = (float)(blue_7_state);  // #1393
                        const float green_7 = (float)(green_7_state);  // #1394
                        const int32_t invalid_2 = (int32_t)(invalid_2_state);  // #1395
                        const float red_7 = (float)(red_7_state);  // #1396
                        blue_8_state = blue_7;  // #1397
                        green_8_state = green_7;  // #1398
                        invalid_3_state = invalid_2;  // #1399
                        red_8_state = red_7;  // #1400
                    } else {
                        blue_8_state = blue_5;  // #1401
                        green_8_state = green_5;  // #1402
                        invalid_3_state = 1;  // #1403
                        red_8_state = red_5;  // #1404
                    }
                    const float blue_8 = (float)(blue_8_state);  // #1405
                    const float green_8 = (float)(green_8_state);  // #1406
                    const int32_t invalid_3 = (int32_t)(invalid_3_state);  // #1407
                    const float red_8 = (float)(red_8_state);  // #1408
                    const int32_t invalid_texture_1 = Max(invalid_texture, invalid_3);  // #884
                    high_b_1_state = blue_8;  // #1409
                    high_g_1_state = green_8;  // #1410
                    high_r_1_state = red_8;  // #1411
                    invalid_texture_2_state = invalid_texture_1;  // #1412
                } else {
                    high_b_1_state = high_b;  // #1413
                    high_g_1_state = high_g;  // #1414
                    high_r_1_state = high_r;  // #1415
                    invalid_texture_2_state = invalid_texture;  // #1416
                }
                const float high_b_1 = (float)(high_b_1_state);  // #1417
                const float high_g_1 = (float)(high_g_1_state);  // #1418
                const float high_r_1 = (float)(high_r_1_state);  // #1419
                const int32_t invalid_texture_2 = (int32_t)(invalid_texture_2_state);  // #1420
                const float remaining = 1.0f - weight;  // #888
                const float red_9 = ((red_4 * remaining) + (high_r_1 * weight)) * red;  // #889 #890 #891 #892
                const float green_9 = ((green_4 * remaining) + (high_g_1 * weight)) * green;  // #893 #894 #895 #896
                blue_10_state = ((blue_4 * remaining) + (high_b_1 * weight)) * blue;  // #897 #898 #899 #900 #1421
                green_10_state = green_9;  // #1422
                invalid_texture_3_state = invalid_texture_2;  // #1423
                red_10_state = red_9;  // #1424
            } else {
                blue_10_state = blue;  // #1425
                green_10_state = green;  // #1426
                invalid_texture_3_state = invalid_texture_carry;  // #1427
                red_10_state = red;  // #1428
            }
            const float blue_10 = (float)(blue_10_state);  // #1429
            const float green_10 = (float)(green_10_state);  // #1430
            const int32_t invalid_texture_3 = (int32_t)(invalid_texture_3_state);  // #1431
            const float red_10 = (float)(red_10_state);  // #1432
            const bool cmp_60 = integers.load(512 + lane_3) != 0LL;  // #908 #909 #910
            uint8_t out_b_2_state = (uint8_t)(0);  // #1433
            uint8_t out_g_2_state = (uint8_t)(0);  // #1434
            uint8_t out_r_2_state = (uint8_t)(0);  // #1435
            if (cmp_60) {  // #976
                const float light = floats.load(192 + lane_3);  // #912 #913
                const bool cmp_61 = red_10 == red_10;  // #915
                bool choice_24_state = false;  // #1436
                if (cmp_61) {  // #919
                    choice_24_state = light == light;  // #916 #1437
                } else {
                    choice_24_state = false;  // #1438
                }
                const bool choice_24 = (bool)(choice_24_state);  // #1439
                int32_t value_21_state = 0;  // #1440
                if (choice_24) {  // #932
                    const int32_t material = (int32_t)((min((float)(max((float)(red_10), (float)(0.0f))), (float)(1.0f)) * 255.0f) + 0.5f);  // #920 #921 #922 #923 #924
                    const float lit = min((float)((float)(material) * light), (float)(255.0f));  // #925 #926 #927
                    value_21_state = (int32_t)(lit + 0.5f);  // #928 #929 #1441
                } else {
                    value_21_state = 0;  // #1442
                }
                const int32_t value_21 = (int32_t)(value_21_state);  // #1443
                const uint8_t out_r_1 = (uint8_t)(value_21);  // #933
                const bool cmp_63 = green_10 == green_10;  // #935
                bool choice_25_state = false;  // #1444
                if (cmp_63) {  // #939
                    choice_25_state = light == light;  // #936 #1445
                } else {
                    choice_25_state = false;  // #1446
                }
                const bool choice_25 = (bool)(choice_25_state);  // #1447
                int32_t value_24_state = 0;  // #1448
                if (choice_25) {  // #952
                    const int32_t material_1 = (int32_t)((min((float)(max((float)(green_10), (float)(0.0f))), (float)(1.0f)) * 255.0f) + 0.5f);  // #940 #941 #942 #943 #944
                    const float lit_1 = min((float)((float)(material_1) * light), (float)(255.0f));  // #945 #946 #947
                    value_24_state = (int32_t)(lit_1 + 0.5f);  // #948 #949 #1449
                } else {
                    value_24_state = 0;  // #1450
                }
                const int32_t value_24 = (int32_t)(value_24_state);  // #1451
                const uint8_t out_g_1 = (uint8_t)(value_24);  // #953
                const bool cmp_65 = blue_10 == blue_10;  // #955
                bool choice_26_state = false;  // #1452
                if (cmp_65) {  // #959
                    choice_26_state = light == light;  // #956 #1453
                } else {
                    choice_26_state = false;  // #1454
                }
                const bool choice_26 = (bool)(choice_26_state);  // #1455
                int32_t value_27_state = 0;  // #1456
                if (choice_26) {  // #972
                    const int32_t material_2 = (int32_t)((min((float)(max((float)(blue_10), (float)(0.0f))), (float)(1.0f)) * 255.0f) + 0.5f);  // #960 #961 #962 #963 #964
                    const float lit_2 = min((float)((float)(material_2) * light), (float)(255.0f));  // #965 #966 #967
                    value_27_state = (int32_t)(lit_2 + 0.5f);  // #968 #969 #1457
                } else {
                    value_27_state = 0;  // #1458
                }
                const int32_t value_27 = (int32_t)(value_27_state);  // #1459
                out_b_2_state = (uint8_t)(value_27);  // #973 #1460
                out_g_2_state = out_g_1;  // #1461
                out_r_2_state = out_r_1;  // #1462
            } else {
                out_b_2_state = (uint8_t)(0);  // #1463
                out_g_2_state = (uint8_t)(0);  // #1464
                out_r_2_state = (uint8_t)(0);  // #1465
            }
            const uint8_t out_b_2 = (uint8_t)(out_b_2_state);  // #1466
            const uint8_t out_g_2 = (uint8_t)(out_g_2_state);  // #1467
            const uint8_t out_r_2 = (uint8_t)(out_r_2_state);  // #1468
            const int32_t mul_64 = 3 * lane_3;  // #977
            packed.store(mul_64, (uint8_t)(out_r_2));  // #979
            packed.store(mul_64 + 1, (uint8_t)(out_g_2));  // #981 #983
            packed.store(mul_64 + 2, (uint8_t)(out_b_2));  // #985 #987
            invalid_texture_4_state = invalid_texture_3;  // #1469
        }
        const int32_t invalid_texture_4 = (int32_t)(invalid_texture_4_state);  // #1471
        state.store(0, (int32_t)(invalid_texture_4));  // #991
        PipeBarrier<PIPE_ALL>();  // #992
        const int32_t mul_67 = 3 * first;  // #993
        const GMTensor<uint8_t> view_23 = rgb[((view * rgb_pitch) + mul_67)];  // #997 #994 #995 #996
        ub_to_gm_pad(view_23, packed, 1, 3 * valid, 0, 0);  // #998 #999
        const GMTensor<int32_t> view_24 = status[((view * (blocks * 8)) + (group * 8))];  // #1002
        ub_to_gm_pad(view_24, state, 1, 32, 0, 0);  // #1003
        PipeBarrier<PIPE_ALL>();  // #1004
    }
    return;  // #1007
}
