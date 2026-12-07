#pragma once
#include "tensorutils_cce.h"
using namespace ascrip;

__aicore__ inline void robocasa_batch_transform_vertices_vec(GM_ADDR vertices_, GM_ADDR entities_, GM_ADDR poses_, GM_ADDR world_from_camera_, GM_ADDR camera_vertices_, int32_t vertex_count, int32_t vertex_words, int32_t pose_count, int32_t vertex_pitch, int32_t views, GM_ADDR workspace)
{
    GMTensor<float> vertices((__gm__ float*)vertices_);
    GMTensor<int64_t> entities((__gm__ int64_t*)entities_);
    GMTensor<float> poses((__gm__ float*)poses_);
    GMTensor<float> world_from_camera((__gm__ float*)world_from_camera_);
    GMTensor<float> camera_vertices((__gm__ float*)camera_vertices_);
    SetAtomicNone();
    ResetMask();
    SetMaskNorm();
    const int32_t core = GetVecIdx();  // #1
    const int32_t view = ascrip::FloorMod<int32_t>(core, views);  // #2
    const int32_t idiv_1 = core / views;  // #544
    const int32_t idiv_2 = core % views;  // #545
    const int32_t vec_count = GetVecNum();  // #4
    const int32_t sub_1 = ((vec_count + views) - 1) - view;  // #5 #6 #7
    const int32_t idiv_9 = sub_1 / views;  // #552
    const int32_t idiv_10 = sub_1 % views;  // #553
    const bool idiv_11 = idiv_10 != 0;  // #554
    const bool idiv_12 = sub_1 < 0;  // #555
    const bool idiv_14 = idiv_12 != false;  // #557
    const bool idiv_15 = idiv_11 && idiv_14;  // #558
    const int32_t idiv_16 = (idiv_15) ? (1) : (0);  // #559
    const int32_t workers = idiv_9 - idiv_16;  // #8
    const GMTensor<float> view_1 = world_from_camera[(view * 16)];  // #9
    const GMTensor<float> view_2 = camera_vertices[(view * vertex_pitch)];  // #10
    const Tensor<float, Position::UB> packed((uint64_t)(0));  // #11
    const Tensor<uint32_t, Position::UB> coordinate_offsets((uint64_t)(1536));  // #12
    const Tensor<uint32_t, Position::UB> pose_offsets((uint64_t)(3072));  // #13
    const Tensor<int64_t, Position::UB> entity_ids((uint64_t)(4608));  // #14
    const Tensor<float, Position::UB> pose_cache((uint64_t)(5632));  // #15
    const Tensor<float, Position::UB> camera_pose((uint64_t)(38400));  // #16
    const Tensor<float, Position::UB> coordinates((uint64_t)(38464));  // #17
    const Tensor<float, Position::UB> object_coefficients((uint64_t)(43072));  // #18
    const Tensor<float, Position::UB> camera_coefficients((uint64_t)(49216));  // #19
    const Tensor<float, Position::UB> work((uint64_t)(55360));  // #20
    gm_to_ub_pad(camera_pose, view_1, 1, 64, 0, 0);  // #21
    if (pose_count <= 512) {  // #22 #25
        const Tensor<float, Position::UB> view_3 = pose_cache;  // #23
        gm_to_ub_pad(view_3, poses, pose_count, 64, 0, 0);  // #24
    }
    for (int32_t word = 0; word < 384; word += 1) {  // #521
        coordinate_offsets.store(word, (uint32_t)((uint32_t)((word / 3) * 12)));  // #26 #27 #28 #30
        pose_offsets.store(word, (uint32_t)((uint32_t)((word % 3) * 4)));  // #31 #32 #33 #35
    }
    PipeBarrier<PIPE_ALL>();  // #38
    const Tensor<float, Position::UB> view_4 = camera_coefficients;  // #39
    ResetMask();  // #40
    vgather((__ubuf__ uint32_t*)(view_4.ptr()), pose_offsets.ptr(), (uint32_t)((uint64_t)(camera_pose.ptr()) + (uint64_t)(0)), (uint16_t)8, (uint8_t)(6));  // #40
    const Tensor<float, Position::UB> view_5 = camera_coefficients[384];  // #41
    PipeBarrier<PIPE_V>();  // c220: V-V hazard #42
    ResetMask();  // #42
    vgather((__ubuf__ uint32_t*)(view_5.ptr()), pose_offsets.ptr(), (uint32_t)((uint64_t)(camera_pose.ptr()) + (uint64_t)(16)), (uint16_t)8, (uint8_t)(6));  // #42
    const Tensor<float, Position::UB> view_6 = camera_coefficients[768];  // #43
    PipeBarrier<PIPE_V>();  // c220: V-V hazard #44
    ResetMask();  // #44
    vgather((__ubuf__ uint32_t*)(view_6.ptr()), pose_offsets.ptr(), (uint32_t)((uint64_t)(camera_pose.ptr()) + (uint64_t)(32)), (uint16_t)8, (uint8_t)(6));  // #44
    PipeBarrier<PIPE_ALL>();  // #45
    for (int32_t word_1 = 0; word_1 < 384; word_1 += 1) {  // #522
        pose_offsets.store(word_1, (uint32_t)((uint32_t)(((word_1 % 3) * 16) + 12)));  // #46 #47 #48 #49 #51
    }
    PipeBarrier<PIPE_ALL>();  // #54
    const Tensor<float, Position::UB> view_7 = camera_coefficients[1152];  // #55
    ResetMask();  // #56
    vgather((__ubuf__ uint32_t*)(view_7.ptr()), pose_offsets.ptr(), (uint32_t)((uint64_t)(camera_pose.ptr()) + (uint64_t)(0)), (uint16_t)8, (uint8_t)(6));  // #56
    PipeBarrier<PIPE_ALL>();  // #57
    const int32_t mul_3 = idiv_1 * 128;  // #58
    const int32_t mul_4 = workers * 128;  // #59
    for (int32_t base = mul_3; ((mul_4) > 0 ? base < vertex_count : base > vertex_count); base += mul_4) {  // #540
        const int32_t valid = Min(128, vertex_count - base);  // #60 #61
        const int32_t mul_5 = 3 * base;  // #62
        const int32_t mul_6 = 3 * valid;  // #63
        if (valid < 128) {  // #64 #67
            PipeBarrier<PIPE_V>();  // c220: V-V hazard #65
            SetMaskCount();  // #65
            SetVectorMask(384);  // #65
            vector_dup(packed.ptr(), (float)(0.0f), (uint8_t)(6), (uint16_t)1, 1, (uint8_t)8, 0);  // #65
            SetMaskNorm();  // #65
            ResetMask();  // #65
            PipeBarrier<PIPE_ALL>();  // #66
        }
        const GMTensor<float> view_8 = vertices[mul_5];  // #70 #68 #69
        gm_to_ub_pad(packed, view_8, 1, mul_6 * 4, 0, 0);  // #541 #71
        const GMTensor<int64_t> view_9 = entities[base];  // #74
        gm_to_ub_pad(entity_ids, view_9, 1, valid * 8, 0, 0);  // #542 #75
        PipeBarrier<PIPE_ALL>();  // #76
        if (pose_count <= 512) {  // #77 #140
            for (int32_t lane = 0; lane < valid; lane += 1) {  // #523
                const int32_t entity = (int32_t)(entity_ids.load(lane));  // #79 #80
                const int32_t base_1 = entity * 64;  // #81
                const int32_t mul_7 = 3 * lane;  // #84
                pose_offsets.store(mul_7, (uint32_t)((uint32_t)(base_1)));  // #83 #87
                pose_offsets.store(mul_7 + 1, (uint32_t)((uint32_t)(base_1 + 16)));  // #91 #88 #89 #93
                pose_offsets.store(mul_7 + 2, (uint32_t)((uint32_t)(base_1 + 32)));  // #97 #94 #95 #99
            }
        } else {
            int32_t cached_3_state = -1;  // #524
            int32_t previous_2_state = -1;  // #525
            for (int32_t lane_1 = 0; lane_1 < valid; lane_1 += 1) {  // #538
                const int32_t cached_carry = (int32_t)(cached_3_state);  // #526
                const int32_t previous_carry = (int32_t)(previous_2_state);  // #527
                const int32_t entity_1 = (int32_t)(entity_ids.load(lane_1));  // #105 #106
                const bool cmp_3 = entity_1 != previous_carry;  // #107
                int32_t cached_2_state = 0;  // #528
                int32_t previous_1_state = 0;  // #529
                if (cmp_3) {  // #118
                    const int32_t cached_1 = cached_carry + 1;  // #108
                    const Tensor<float, Position::UB> view_10 = pose_cache[(cached_1 * 16)];  // #111
                    const GMTensor<float> view_11 = poses[(entity_1 * 16)];  // #114
                    gm_to_ub_pad(view_10, view_11, 1, 64, 0, 0);  // #115
                    cached_2_state = cached_1;  // #530
                    previous_1_state = entity_1;  // #531
                } else {
                    cached_2_state = cached_carry;  // #532
                    previous_1_state = previous_carry;  // #533
                }
                const int32_t cached_2 = (int32_t)(cached_2_state);  // #534
                const int32_t previous_1 = (int32_t)(previous_1_state);  // #535
                const int32_t base_2 = cached_2 * 64;  // #119
                const int32_t mul_10 = 3 * lane_1;  // #122
                pose_offsets.store(mul_10, (uint32_t)((uint32_t)(base_2)));  // #121 #125
                pose_offsets.store(mul_10 + 1, (uint32_t)((uint32_t)(base_2 + 16)));  // #129 #126 #127 #131
                pose_offsets.store(mul_10 + 2, (uint32_t)((uint32_t)(base_2 + 32)));  // #135 #132 #133 #137
                cached_3_state = cached_2;  // #536
                previous_2_state = previous_1;  // #537
            }
        }
        for (int32_t lane_2 = valid; lane_2 < 128; lane_2 += 1) {  // #539
            const int32_t mul_13 = 3 * lane_2;  // #142
            pose_offsets.store(mul_13, (uint32_t)(0U));  // #145
            pose_offsets.store(mul_13 + 1, (uint32_t)(16U));  // #148 #150
            pose_offsets.store(mul_13 + 2, (uint32_t)(32U));  // #153 #155
        }
        PipeBarrier<PIPE_ALL>();  // #158
        const Tensor<float, Position::UB> view_12 = coordinates;  // #159
        ResetMask();  // #160
        vgather((__ubuf__ uint32_t*)(view_12.ptr()), coordinate_offsets.ptr(), (uint32_t)((uint64_t)(packed.ptr()) + (uint64_t)(0)), (uint16_t)8, (uint8_t)(6));  // #160
        const Tensor<float, Position::UB> view_13 = coordinates[384];  // #161
        PipeBarrier<PIPE_V>();  // c220: V-V hazard #162
        ResetMask();  // #162
        vgather((__ubuf__ uint32_t*)(view_13.ptr()), coordinate_offsets.ptr(), (uint32_t)((uint64_t)(packed.ptr()) + (uint64_t)(4)), (uint16_t)8, (uint8_t)(6));  // #162
        const Tensor<float, Position::UB> view_14 = coordinates[768];  // #163
        PipeBarrier<PIPE_V>();  // c220: V-V hazard #164
        ResetMask();  // #164
        vgather((__ubuf__ uint32_t*)(view_14.ptr()), coordinate_offsets.ptr(), (uint32_t)((uint64_t)(packed.ptr()) + (uint64_t)(8)), (uint16_t)8, (uint8_t)(6));  // #164
        PipeBarrier<PIPE_V>();  // #165
        const Tensor<float, Position::UB> view_15 = object_coefficients;  // #166
        ResetMask();  // #167
        vgather((__ubuf__ uint32_t*)(view_15.ptr()), pose_offsets.ptr(), (uint32_t)((uint64_t)(pose_cache.ptr()) + (uint64_t)(0)), (uint16_t)8, (uint8_t)(6));  // #167
        const Tensor<float, Position::UB> view_16 = object_coefficients[384];  // #168
        PipeBarrier<PIPE_V>();  // c220: V-V hazard #169
        ResetMask();  // #169
        vgather((__ubuf__ uint32_t*)(view_16.ptr()), pose_offsets.ptr(), (uint32_t)((uint64_t)(pose_cache.ptr()) + (uint64_t)(4)), (uint16_t)8, (uint8_t)(6));  // #169
        const Tensor<float, Position::UB> view_17 = object_coefficients[768];  // #170
        PipeBarrier<PIPE_V>();  // c220: V-V hazard #171
        ResetMask();  // #171
        vgather((__ubuf__ uint32_t*)(view_17.ptr()), pose_offsets.ptr(), (uint32_t)((uint64_t)(pose_cache.ptr()) + (uint64_t)(8)), (uint16_t)8, (uint8_t)(6));  // #171
        const Tensor<float, Position::UB> view_18 = object_coefficients[1152];  // #172
        PipeBarrier<PIPE_V>();  // c220: V-V hazard #173
        ResetMask();  // #173
        vgather((__ubuf__ uint32_t*)(view_18.ptr()), pose_offsets.ptr(), (uint32_t)((uint64_t)(pose_cache.ptr()) + (uint64_t)(12)), (uint16_t)8, (uint8_t)(6));  // #173
        PipeBarrier<PIPE_V>();  // #174
        const Tensor<float, Position::UB> view_19 = packed;  // #175
        const Tensor<float, Position::UB> view_20 = work;  // #176
        const Tensor<float, Position::UB> view_21 = work[1152];  // #177
        const Tensor<float, Position::UB> view_22 = coordinates;  // #178
        const Tensor<float, Position::UB> view_23 = object_coefficients;  // #179
        const Tensor<float, Position::UB> view_24 = work[4224];  // #180
        const Tensor<float, Position::UB> view_25 = work[4608];  // #181
        const Tensor<float, Position::UB> view_26 = work[4992];  // #182
        const Tensor<float, Position::UB> view_27 = work[5376];  // #183
        const Tensor<float, Position::UB> view_28 = work[5760];  // #184
        const Tensor<float, Position::UB> view_29 = work[6144];  // #185
        const Tensor<float, Position::UB> view_30 = work[6528];  // #186
        const Tensor<float, Position::UB> view_31 = work[6912];  // #187
        SetMaskCount();  // #188
        SetVectorMask(384);  // #188
        vmul(view_20.ptr(), view_22.ptr(), view_23.ptr(), (uint8_t)(6), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)8, (uint8_t)8, (uint8_t)8);  // #188
        SetMaskNorm();  // #188
        ResetMask();  // #188
        PipeBarrier<PIPE_V>();  // c220: V-V hazard #189
        SetMaskCount();  // #189
        SetVectorMask(384);  // #189
        vmuls(view_24.ptr(), view_22.ptr(), (float)(4097.0f), (uint8_t)(6), (uint16_t)1, (uint16_t)1, (uint16_t)8, (uint16_t)8);  // #189
        SetMaskNorm();  // #189
        ResetMask();  // #189
        PipeBarrier<PIPE_V>();  // c220: V-V hazard #190
        SetMaskCount();  // #190
        SetVectorMask(384);  // #190
        vmuls(view_26.ptr(), view_23.ptr(), (float)(4097.0f), (uint8_t)(6), (uint16_t)1, (uint16_t)1, (uint16_t)8, (uint16_t)8);  // #190
        SetMaskNorm();  // #190
        ResetMask();  // #190
        PipeBarrier<PIPE_V>();  // #191
        SetMaskCount();  // #192
        SetVectorMask(384);  // #192
        vsub(view_25.ptr(), view_24.ptr(), view_22.ptr(), (uint8_t)(6), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)8, (uint8_t)8, (uint8_t)8);  // #192
        SetMaskNorm();  // #192
        ResetMask();  // #192
        PipeBarrier<PIPE_V>();  // c220: V-V hazard #193
        SetMaskCount();  // #193
        SetVectorMask(384);  // #193
        vsub(view_27.ptr(), view_26.ptr(), view_23.ptr(), (uint8_t)(6), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)8, (uint8_t)8, (uint8_t)8);  // #193
        SetMaskNorm();  // #193
        ResetMask();  // #193
        PipeBarrier<PIPE_V>();  // #194
        SetMaskCount();  // #195
        SetVectorMask(384);  // #195
        vsub(view_24.ptr(), view_24.ptr(), view_25.ptr(), (uint8_t)(6), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)8, (uint8_t)8, (uint8_t)8);  // #195
        SetMaskNorm();  // #195
        ResetMask();  // #195
        PipeBarrier<PIPE_V>();  // c220: V-V hazard #196
        SetMaskCount();  // #196
        SetVectorMask(384);  // #196
        vsub(view_26.ptr(), view_26.ptr(), view_27.ptr(), (uint8_t)(6), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)8, (uint8_t)8, (uint8_t)8);  // #196
        SetMaskNorm();  // #196
        ResetMask();  // #196
        PipeBarrier<PIPE_V>();  // #197
        SetMaskCount();  // #198
        SetVectorMask(384);  // #198
        vsub(view_25.ptr(), view_22.ptr(), view_24.ptr(), (uint8_t)(6), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)8, (uint8_t)8, (uint8_t)8);  // #198
        SetMaskNorm();  // #198
        ResetMask();  // #198
        PipeBarrier<PIPE_V>();  // c220: V-V hazard #199
        SetMaskCount();  // #199
        SetVectorMask(384);  // #199
        vsub(view_27.ptr(), view_23.ptr(), view_26.ptr(), (uint8_t)(6), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)8, (uint8_t)8, (uint8_t)8);  // #199
        SetMaskNorm();  // #199
        ResetMask();  // #199
        PipeBarrier<PIPE_V>();  // #200
        SetMaskCount();  // #201
        SetVectorMask(384);  // #201
        vmul(view_28.ptr(), view_24.ptr(), view_26.ptr(), (uint8_t)(6), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)8, (uint8_t)8, (uint8_t)8);  // #201
        SetMaskNorm();  // #201
        ResetMask();  // #201
        PipeBarrier<PIPE_V>();  // c220: V-V hazard #202
        SetMaskCount();  // #202
        SetVectorMask(384);  // #202
        vmul(view_29.ptr(), view_25.ptr(), view_26.ptr(), (uint8_t)(6), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)8, (uint8_t)8, (uint8_t)8);  // #202
        SetMaskNorm();  // #202
        ResetMask();  // #202
        PipeBarrier<PIPE_V>();  // c220: V-V hazard #203
        SetMaskCount();  // #203
        SetVectorMask(384);  // #203
        vmul(view_30.ptr(), view_24.ptr(), view_27.ptr(), (uint8_t)(6), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)8, (uint8_t)8, (uint8_t)8);  // #203
        SetMaskNorm();  // #203
        ResetMask();  // #203
        PipeBarrier<PIPE_V>();  // c220: V-V hazard #204
        SetMaskCount();  // #204
        SetVectorMask(384);  // #204
        vmul(view_31.ptr(), view_25.ptr(), view_27.ptr(), (uint8_t)(6), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)8, (uint8_t)8, (uint8_t)8);  // #204
        SetMaskNorm();  // #204
        ResetMask();  // #204
        PipeBarrier<PIPE_V>();  // #205
        SetMaskCount();  // #206
        SetVectorMask(384);  // #206
        vsub(view_21.ptr(), view_20.ptr(), view_28.ptr(), (uint8_t)(6), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)8, (uint8_t)8, (uint8_t)8);  // #206
        SetMaskNorm();  // #206
        ResetMask();  // #206
        PipeBarrier<PIPE_V>();  // #207
        SetMaskCount();  // #208
        SetVectorMask(384);  // #208
        vsub(view_21.ptr(), view_21.ptr(), view_29.ptr(), (uint8_t)(6), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)8, (uint8_t)8, (uint8_t)8);  // #208
        SetMaskNorm();  // #208
        ResetMask();  // #208
        PipeBarrier<PIPE_V>();  // #209
        SetMaskCount();  // #210
        SetVectorMask(384);  // #210
        vsub(view_21.ptr(), view_21.ptr(), view_30.ptr(), (uint8_t)(6), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)8, (uint8_t)8, (uint8_t)8);  // #210
        SetMaskNorm();  // #210
        ResetMask();  // #210
        PipeBarrier<PIPE_V>();  // #211
        SetMaskCount();  // #212
        SetVectorMask(384);  // #212
        vsub(view_21.ptr(), view_31.ptr(), view_21.ptr(), (uint8_t)(6), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)8, (uint8_t)8, (uint8_t)8);  // #212
        SetMaskNorm();  // #212
        ResetMask();  // #212
        PipeBarrier<PIPE_V>();  // #213
        const Tensor<float, Position::UB> view_32 = work[384];  // #214
        const Tensor<float, Position::UB> view_33 = work[1536];  // #215
        const Tensor<float, Position::UB> view_34 = coordinates[384];  // #216
        const Tensor<float, Position::UB> view_35 = object_coefficients[384];  // #217
        const Tensor<float, Position::UB> view_36 = work[4224];  // #218
        const Tensor<float, Position::UB> view_37 = work[4608];  // #219
        const Tensor<float, Position::UB> view_38 = work[4992];  // #220
        const Tensor<float, Position::UB> view_39 = work[5376];  // #221
        const Tensor<float, Position::UB> view_40 = work[5760];  // #222
        const Tensor<float, Position::UB> view_41 = work[6144];  // #223
        const Tensor<float, Position::UB> view_42 = work[6528];  // #224
        const Tensor<float, Position::UB> view_43 = work[6912];  // #225
        SetMaskCount();  // #226
        SetVectorMask(384);  // #226
        vmul(view_32.ptr(), view_34.ptr(), view_35.ptr(), (uint8_t)(6), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)8, (uint8_t)8, (uint8_t)8);  // #226
        SetMaskNorm();  // #226
        ResetMask();  // #226
        PipeBarrier<PIPE_V>();  // c220: V-V hazard #227
        SetMaskCount();  // #227
        SetVectorMask(384);  // #227
        vmuls(view_36.ptr(), view_34.ptr(), (float)(4097.0f), (uint8_t)(6), (uint16_t)1, (uint16_t)1, (uint16_t)8, (uint16_t)8);  // #227
        SetMaskNorm();  // #227
        ResetMask();  // #227
        PipeBarrier<PIPE_V>();  // c220: V-V hazard #228
        SetMaskCount();  // #228
        SetVectorMask(384);  // #228
        vmuls(view_38.ptr(), view_35.ptr(), (float)(4097.0f), (uint8_t)(6), (uint16_t)1, (uint16_t)1, (uint16_t)8, (uint16_t)8);  // #228
        SetMaskNorm();  // #228
        ResetMask();  // #228
        PipeBarrier<PIPE_V>();  // #229
        SetMaskCount();  // #230
        SetVectorMask(384);  // #230
        vsub(view_37.ptr(), view_36.ptr(), view_34.ptr(), (uint8_t)(6), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)8, (uint8_t)8, (uint8_t)8);  // #230
        SetMaskNorm();  // #230
        ResetMask();  // #230
        PipeBarrier<PIPE_V>();  // c220: V-V hazard #231
        SetMaskCount();  // #231
        SetVectorMask(384);  // #231
        vsub(view_39.ptr(), view_38.ptr(), view_35.ptr(), (uint8_t)(6), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)8, (uint8_t)8, (uint8_t)8);  // #231
        SetMaskNorm();  // #231
        ResetMask();  // #231
        PipeBarrier<PIPE_V>();  // #232
        SetMaskCount();  // #233
        SetVectorMask(384);  // #233
        vsub(view_36.ptr(), view_36.ptr(), view_37.ptr(), (uint8_t)(6), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)8, (uint8_t)8, (uint8_t)8);  // #233
        SetMaskNorm();  // #233
        ResetMask();  // #233
        PipeBarrier<PIPE_V>();  // c220: V-V hazard #234
        SetMaskCount();  // #234
        SetVectorMask(384);  // #234
        vsub(view_38.ptr(), view_38.ptr(), view_39.ptr(), (uint8_t)(6), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)8, (uint8_t)8, (uint8_t)8);  // #234
        SetMaskNorm();  // #234
        ResetMask();  // #234
        PipeBarrier<PIPE_V>();  // #235
        SetMaskCount();  // #236
        SetVectorMask(384);  // #236
        vsub(view_37.ptr(), view_34.ptr(), view_36.ptr(), (uint8_t)(6), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)8, (uint8_t)8, (uint8_t)8);  // #236
        SetMaskNorm();  // #236
        ResetMask();  // #236
        PipeBarrier<PIPE_V>();  // c220: V-V hazard #237
        SetMaskCount();  // #237
        SetVectorMask(384);  // #237
        vsub(view_39.ptr(), view_35.ptr(), view_38.ptr(), (uint8_t)(6), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)8, (uint8_t)8, (uint8_t)8);  // #237
        SetMaskNorm();  // #237
        ResetMask();  // #237
        PipeBarrier<PIPE_V>();  // #238
        SetMaskCount();  // #239
        SetVectorMask(384);  // #239
        vmul(view_40.ptr(), view_36.ptr(), view_38.ptr(), (uint8_t)(6), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)8, (uint8_t)8, (uint8_t)8);  // #239
        SetMaskNorm();  // #239
        ResetMask();  // #239
        PipeBarrier<PIPE_V>();  // c220: V-V hazard #240
        SetMaskCount();  // #240
        SetVectorMask(384);  // #240
        vmul(view_41.ptr(), view_37.ptr(), view_38.ptr(), (uint8_t)(6), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)8, (uint8_t)8, (uint8_t)8);  // #240
        SetMaskNorm();  // #240
        ResetMask();  // #240
        PipeBarrier<PIPE_V>();  // c220: V-V hazard #241
        SetMaskCount();  // #241
        SetVectorMask(384);  // #241
        vmul(view_42.ptr(), view_36.ptr(), view_39.ptr(), (uint8_t)(6), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)8, (uint8_t)8, (uint8_t)8);  // #241
        SetMaskNorm();  // #241
        ResetMask();  // #241
        PipeBarrier<PIPE_V>();  // c220: V-V hazard #242
        SetMaskCount();  // #242
        SetVectorMask(384);  // #242
        vmul(view_43.ptr(), view_37.ptr(), view_39.ptr(), (uint8_t)(6), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)8, (uint8_t)8, (uint8_t)8);  // #242
        SetMaskNorm();  // #242
        ResetMask();  // #242
        PipeBarrier<PIPE_V>();  // #243
        SetMaskCount();  // #244
        SetVectorMask(384);  // #244
        vsub(view_33.ptr(), view_32.ptr(), view_40.ptr(), (uint8_t)(6), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)8, (uint8_t)8, (uint8_t)8);  // #244
        SetMaskNorm();  // #244
        ResetMask();  // #244
        PipeBarrier<PIPE_V>();  // #245
        SetMaskCount();  // #246
        SetVectorMask(384);  // #246
        vsub(view_33.ptr(), view_33.ptr(), view_41.ptr(), (uint8_t)(6), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)8, (uint8_t)8, (uint8_t)8);  // #246
        SetMaskNorm();  // #246
        ResetMask();  // #246
        PipeBarrier<PIPE_V>();  // #247
        SetMaskCount();  // #248
        SetVectorMask(384);  // #248
        vsub(view_33.ptr(), view_33.ptr(), view_42.ptr(), (uint8_t)(6), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)8, (uint8_t)8, (uint8_t)8);  // #248
        SetMaskNorm();  // #248
        ResetMask();  // #248
        PipeBarrier<PIPE_V>();  // #249
        SetMaskCount();  // #250
        SetVectorMask(384);  // #250
        vsub(view_33.ptr(), view_43.ptr(), view_33.ptr(), (uint8_t)(6), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)8, (uint8_t)8, (uint8_t)8);  // #250
        SetMaskNorm();  // #250
        ResetMask();  // #250
        PipeBarrier<PIPE_V>();  // #251
        const Tensor<float, Position::UB> view_44 = work[768];  // #252
        const Tensor<float, Position::UB> view_45 = work[1920];  // #253
        const Tensor<float, Position::UB> view_46 = coordinates[768];  // #254
        const Tensor<float, Position::UB> view_47 = object_coefficients[768];  // #255
        const Tensor<float, Position::UB> view_48 = work[4224];  // #256
        const Tensor<float, Position::UB> view_49 = work[4608];  // #257
        const Tensor<float, Position::UB> view_50 = work[4992];  // #258
        const Tensor<float, Position::UB> view_51 = work[5376];  // #259
        const Tensor<float, Position::UB> view_52 = work[5760];  // #260
        const Tensor<float, Position::UB> view_53 = work[6144];  // #261
        const Tensor<float, Position::UB> view_54 = work[6528];  // #262
        const Tensor<float, Position::UB> view_55 = work[6912];  // #263
        SetMaskCount();  // #264
        SetVectorMask(384);  // #264
        vmul(view_44.ptr(), view_46.ptr(), view_47.ptr(), (uint8_t)(6), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)8, (uint8_t)8, (uint8_t)8);  // #264
        SetMaskNorm();  // #264
        ResetMask();  // #264
        PipeBarrier<PIPE_V>();  // c220: V-V hazard #265
        SetMaskCount();  // #265
        SetVectorMask(384);  // #265
        vmuls(view_48.ptr(), view_46.ptr(), (float)(4097.0f), (uint8_t)(6), (uint16_t)1, (uint16_t)1, (uint16_t)8, (uint16_t)8);  // #265
        SetMaskNorm();  // #265
        ResetMask();  // #265
        PipeBarrier<PIPE_V>();  // c220: V-V hazard #266
        SetMaskCount();  // #266
        SetVectorMask(384);  // #266
        vmuls(view_50.ptr(), view_47.ptr(), (float)(4097.0f), (uint8_t)(6), (uint16_t)1, (uint16_t)1, (uint16_t)8, (uint16_t)8);  // #266
        SetMaskNorm();  // #266
        ResetMask();  // #266
        PipeBarrier<PIPE_V>();  // #267
        SetMaskCount();  // #268
        SetVectorMask(384);  // #268
        vsub(view_49.ptr(), view_48.ptr(), view_46.ptr(), (uint8_t)(6), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)8, (uint8_t)8, (uint8_t)8);  // #268
        SetMaskNorm();  // #268
        ResetMask();  // #268
        PipeBarrier<PIPE_V>();  // c220: V-V hazard #269
        SetMaskCount();  // #269
        SetVectorMask(384);  // #269
        vsub(view_51.ptr(), view_50.ptr(), view_47.ptr(), (uint8_t)(6), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)8, (uint8_t)8, (uint8_t)8);  // #269
        SetMaskNorm();  // #269
        ResetMask();  // #269
        PipeBarrier<PIPE_V>();  // #270
        SetMaskCount();  // #271
        SetVectorMask(384);  // #271
        vsub(view_48.ptr(), view_48.ptr(), view_49.ptr(), (uint8_t)(6), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)8, (uint8_t)8, (uint8_t)8);  // #271
        SetMaskNorm();  // #271
        ResetMask();  // #271
        PipeBarrier<PIPE_V>();  // c220: V-V hazard #272
        SetMaskCount();  // #272
        SetVectorMask(384);  // #272
        vsub(view_50.ptr(), view_50.ptr(), view_51.ptr(), (uint8_t)(6), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)8, (uint8_t)8, (uint8_t)8);  // #272
        SetMaskNorm();  // #272
        ResetMask();  // #272
        PipeBarrier<PIPE_V>();  // #273
        SetMaskCount();  // #274
        SetVectorMask(384);  // #274
        vsub(view_49.ptr(), view_46.ptr(), view_48.ptr(), (uint8_t)(6), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)8, (uint8_t)8, (uint8_t)8);  // #274
        SetMaskNorm();  // #274
        ResetMask();  // #274
        PipeBarrier<PIPE_V>();  // c220: V-V hazard #275
        SetMaskCount();  // #275
        SetVectorMask(384);  // #275
        vsub(view_51.ptr(), view_47.ptr(), view_50.ptr(), (uint8_t)(6), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)8, (uint8_t)8, (uint8_t)8);  // #275
        SetMaskNorm();  // #275
        ResetMask();  // #275
        PipeBarrier<PIPE_V>();  // #276
        SetMaskCount();  // #277
        SetVectorMask(384);  // #277
        vmul(view_52.ptr(), view_48.ptr(), view_50.ptr(), (uint8_t)(6), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)8, (uint8_t)8, (uint8_t)8);  // #277
        SetMaskNorm();  // #277
        ResetMask();  // #277
        PipeBarrier<PIPE_V>();  // c220: V-V hazard #278
        SetMaskCount();  // #278
        SetVectorMask(384);  // #278
        vmul(view_53.ptr(), view_49.ptr(), view_50.ptr(), (uint8_t)(6), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)8, (uint8_t)8, (uint8_t)8);  // #278
        SetMaskNorm();  // #278
        ResetMask();  // #278
        PipeBarrier<PIPE_V>();  // c220: V-V hazard #279
        SetMaskCount();  // #279
        SetVectorMask(384);  // #279
        vmul(view_54.ptr(), view_48.ptr(), view_51.ptr(), (uint8_t)(6), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)8, (uint8_t)8, (uint8_t)8);  // #279
        SetMaskNorm();  // #279
        ResetMask();  // #279
        PipeBarrier<PIPE_V>();  // c220: V-V hazard #280
        SetMaskCount();  // #280
        SetVectorMask(384);  // #280
        vmul(view_55.ptr(), view_49.ptr(), view_51.ptr(), (uint8_t)(6), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)8, (uint8_t)8, (uint8_t)8);  // #280
        SetMaskNorm();  // #280
        ResetMask();  // #280
        PipeBarrier<PIPE_V>();  // #281
        SetMaskCount();  // #282
        SetVectorMask(384);  // #282
        vsub(view_45.ptr(), view_44.ptr(), view_52.ptr(), (uint8_t)(6), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)8, (uint8_t)8, (uint8_t)8);  // #282
        SetMaskNorm();  // #282
        ResetMask();  // #282
        PipeBarrier<PIPE_V>();  // #283
        SetMaskCount();  // #284
        SetVectorMask(384);  // #284
        vsub(view_45.ptr(), view_45.ptr(), view_53.ptr(), (uint8_t)(6), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)8, (uint8_t)8, (uint8_t)8);  // #284
        SetMaskNorm();  // #284
        ResetMask();  // #284
        PipeBarrier<PIPE_V>();  // #285
        SetMaskCount();  // #286
        SetVectorMask(384);  // #286
        vsub(view_45.ptr(), view_45.ptr(), view_54.ptr(), (uint8_t)(6), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)8, (uint8_t)8, (uint8_t)8);  // #286
        SetMaskNorm();  // #286
        ResetMask();  // #286
        PipeBarrier<PIPE_V>();  // #287
        SetMaskCount();  // #288
        SetVectorMask(384);  // #288
        vsub(view_45.ptr(), view_55.ptr(), view_45.ptr(), (uint8_t)(6), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)8, (uint8_t)8, (uint8_t)8);  // #288
        SetMaskNorm();  // #288
        ResetMask();  // #288
        PipeBarrier<PIPE_V>();  // #289
        const Tensor<float, Position::UB> view_56 = work[3456];  // #290
        const Tensor<float, Position::UB> view_57 = work[3840];  // #291
        const Tensor<float, Position::UB> view_58 = work[2304];  // #292
        const Tensor<float, Position::UB> view_59 = work[2688];  // #293
        const Tensor<float, Position::UB> view_60 = work;  // #294
        const Tensor<float, Position::UB> view_61 = work[384];  // #295
        SetMaskCount();  // #296
        SetVectorMask(384);  // #296
        vadd(view_58.ptr(), view_60.ptr(), view_61.ptr(), (uint8_t)(6), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)8, (uint8_t)8, (uint8_t)8);  // #296
        SetMaskNorm();  // #296
        ResetMask();  // #296
        PipeBarrier<PIPE_V>();  // #297
        SetMaskCount();  // #298
        SetVectorMask(384);  // #298
        vsub(view_57.ptr(), view_58.ptr(), view_60.ptr(), (uint8_t)(6), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)8, (uint8_t)8, (uint8_t)8);  // #298
        SetMaskNorm();  // #298
        ResetMask();  // #298
        PipeBarrier<PIPE_V>();  // #299
        SetMaskCount();  // #300
        SetVectorMask(384);  // #300
        vsub(view_56.ptr(), view_58.ptr(), view_57.ptr(), (uint8_t)(6), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)8, (uint8_t)8, (uint8_t)8);  // #300
        SetMaskNorm();  // #300
        ResetMask();  // #300
        PipeBarrier<PIPE_V>();  // c220: V-V hazard #301
        SetMaskCount();  // #301
        SetVectorMask(384);  // #301
        vsub(view_57.ptr(), view_61.ptr(), view_57.ptr(), (uint8_t)(6), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)8, (uint8_t)8, (uint8_t)8);  // #301
        SetMaskNorm();  // #301
        ResetMask();  // #301
        PipeBarrier<PIPE_V>();  // #302
        SetMaskCount();  // #303
        SetVectorMask(384);  // #303
        vsub(view_56.ptr(), view_60.ptr(), view_56.ptr(), (uint8_t)(6), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)8, (uint8_t)8, (uint8_t)8);  // #303
        SetMaskNorm();  // #303
        ResetMask();  // #303
        PipeBarrier<PIPE_V>();  // #304
        SetMaskCount();  // #305
        SetVectorMask(384);  // #305
        vadd(view_59.ptr(), view_56.ptr(), view_57.ptr(), (uint8_t)(6), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)8, (uint8_t)8, (uint8_t)8);  // #305
        SetMaskNorm();  // #305
        ResetMask();  // #305
        PipeBarrier<PIPE_V>();  // #306
        const Tensor<float, Position::UB> view_62 = work[3072];  // #307
        const Tensor<float, Position::UB> view_63 = work[2304];  // #308
        const Tensor<float, Position::UB> view_64 = work[768];  // #309
        SetMaskCount();  // #310
        SetVectorMask(384);  // #310
        vadd(view_19.ptr(), view_63.ptr(), view_64.ptr(), (uint8_t)(6), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)8, (uint8_t)8, (uint8_t)8);  // #310
        SetMaskNorm();  // #310
        ResetMask();  // #310
        PipeBarrier<PIPE_V>();  // #311
        SetMaskCount();  // #312
        SetVectorMask(384);  // #312
        vsub(view_57.ptr(), view_19.ptr(), view_63.ptr(), (uint8_t)(6), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)8, (uint8_t)8, (uint8_t)8);  // #312
        SetMaskNorm();  // #312
        ResetMask();  // #312
        PipeBarrier<PIPE_V>();  // #313
        SetMaskCount();  // #314
        SetVectorMask(384);  // #314
        vsub(view_56.ptr(), view_19.ptr(), view_57.ptr(), (uint8_t)(6), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)8, (uint8_t)8, (uint8_t)8);  // #314
        SetMaskNorm();  // #314
        ResetMask();  // #314
        PipeBarrier<PIPE_V>();  // c220: V-V hazard #315
        SetMaskCount();  // #315
        SetVectorMask(384);  // #315
        vsub(view_57.ptr(), view_64.ptr(), view_57.ptr(), (uint8_t)(6), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)8, (uint8_t)8, (uint8_t)8);  // #315
        SetMaskNorm();  // #315
        ResetMask();  // #315
        PipeBarrier<PIPE_V>();  // #316
        SetMaskCount();  // #317
        SetVectorMask(384);  // #317
        vsub(view_56.ptr(), view_63.ptr(), view_56.ptr(), (uint8_t)(6), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)8, (uint8_t)8, (uint8_t)8);  // #317
        SetMaskNorm();  // #317
        ResetMask();  // #317
        PipeBarrier<PIPE_V>();  // #318
        SetMaskCount();  // #319
        SetVectorMask(384);  // #319
        vadd(view_62.ptr(), view_56.ptr(), view_57.ptr(), (uint8_t)(6), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)8, (uint8_t)8, (uint8_t)8);  // #319
        SetMaskNorm();  // #319
        ResetMask();  // #319
        PipeBarrier<PIPE_V>();  // #320
        const Tensor<float, Position::UB> correction = work[1152];  // #321
        const Tensor<float, Position::UB> view_65 = work[1536];  // #322
        SetMaskCount();  // #323
        SetVectorMask(384);  // #323
        vadd(correction.ptr(), correction.ptr(), view_65.ptr(), (uint8_t)(6), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)8, (uint8_t)8, (uint8_t)8);  // #323
        SetMaskNorm();  // #323
        ResetMask();  // #323
        const Tensor<float, Position::UB> view_66 = work[2688];  // #324
        const Tensor<float, Position::UB> view_67 = work[2688];  // #325
        const Tensor<float, Position::UB> view_68 = work[3072];  // #326
        PipeBarrier<PIPE_V>();  // c220: V-V hazard #327
        SetMaskCount();  // #327
        SetVectorMask(384);  // #327
        vadd(view_66.ptr(), view_67.ptr(), view_68.ptr(), (uint8_t)(6), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)8, (uint8_t)8, (uint8_t)8);  // #327
        SetMaskNorm();  // #327
        ResetMask();  // #327
        PipeBarrier<PIPE_V>();  // #328
        const Tensor<float, Position::UB> view_69 = work[1920];  // #329
        SetMaskCount();  // #330
        SetVectorMask(384);  // #330
        vadd(correction.ptr(), correction.ptr(), view_69.ptr(), (uint8_t)(6), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)8, (uint8_t)8, (uint8_t)8);  // #330
        SetMaskNorm();  // #330
        ResetMask();  // #330
        PipeBarrier<PIPE_V>();  // #331
        const Tensor<float, Position::UB> view_70 = work[2688];  // #332
        SetMaskCount();  // #333
        SetVectorMask(384);  // #333
        vadd(correction.ptr(), view_70.ptr(), correction.ptr(), (uint8_t)(6), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)8, (uint8_t)8, (uint8_t)8);  // #333
        SetMaskNorm();  // #333
        ResetMask();  // #333
        PipeBarrier<PIPE_V>();  // #334
        SetMaskCount();  // #335
        SetVectorMask(384);  // #335
        vadd(view_19.ptr(), view_19.ptr(), correction.ptr(), (uint8_t)(6), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)8, (uint8_t)8, (uint8_t)8);  // #335
        SetMaskNorm();  // #335
        ResetMask();  // #335
        PipeBarrier<PIPE_V>();  // #336
        const Tensor<float, Position::UB> view_71 = object_coefficients[1152];  // #337
        SetMaskCount();  // #338
        SetVectorMask(384);  // #338
        vadd(packed.ptr(), packed.ptr(), view_71.ptr(), (uint8_t)(6), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)8, (uint8_t)8, (uint8_t)8);  // #338
        SetMaskNorm();  // #338
        ResetMask();  // #338
        PipeBarrier<PIPE_V>();  // #339
        const Tensor<float, Position::UB> view_72 = camera_coefficients[1152];  // #340
        SetMaskCount();  // #341
        SetVectorMask(384);  // #341
        vsub(packed.ptr(), packed.ptr(), view_72.ptr(), (uint8_t)(6), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)8, (uint8_t)8, (uint8_t)8);  // #341
        SetMaskNorm();  // #341
        ResetMask();  // #341
        PipeBarrier<PIPE_V>();  // #342
        const Tensor<float, Position::UB> view_73 = coordinates;  // #343
        ResetMask();  // #344
        vgather((__ubuf__ uint32_t*)(view_73.ptr()), coordinate_offsets.ptr(), (uint32_t)((uint64_t)(packed.ptr()) + (uint64_t)(0)), (uint16_t)8, (uint8_t)(6));  // #344
        const Tensor<float, Position::UB> view_74 = coordinates[384];  // #345
        PipeBarrier<PIPE_V>();  // c220: V-V hazard #346
        ResetMask();  // #346
        vgather((__ubuf__ uint32_t*)(view_74.ptr()), coordinate_offsets.ptr(), (uint32_t)((uint64_t)(packed.ptr()) + (uint64_t)(4)), (uint16_t)8, (uint8_t)(6));  // #346
        const Tensor<float, Position::UB> view_75 = coordinates[768];  // #347
        PipeBarrier<PIPE_V>();  // c220: V-V hazard #348
        ResetMask();  // #348
        vgather((__ubuf__ uint32_t*)(view_75.ptr()), coordinate_offsets.ptr(), (uint32_t)((uint64_t)(packed.ptr()) + (uint64_t)(8)), (uint16_t)8, (uint8_t)(6));  // #348
        PipeBarrier<PIPE_V>();  // #349
        const Tensor<float, Position::UB> view_76 = packed;  // #350
        const Tensor<float, Position::UB> view_77 = work;  // #351
        const Tensor<float, Position::UB> view_78 = work[1152];  // #352
        const Tensor<float, Position::UB> view_79 = coordinates;  // #353
        const Tensor<float, Position::UB> view_80 = camera_coefficients;  // #354
        const Tensor<float, Position::UB> view_81 = work[4224];  // #355
        const Tensor<float, Position::UB> view_82 = work[4608];  // #356
        const Tensor<float, Position::UB> view_83 = work[4992];  // #357
        const Tensor<float, Position::UB> view_84 = work[5376];  // #358
        const Tensor<float, Position::UB> view_85 = work[5760];  // #359
        const Tensor<float, Position::UB> view_86 = work[6144];  // #360
        const Tensor<float, Position::UB> view_87 = work[6528];  // #361
        const Tensor<float, Position::UB> view_88 = work[6912];  // #362
        SetMaskCount();  // #363
        SetVectorMask(384);  // #363
        vmul(view_77.ptr(), view_79.ptr(), view_80.ptr(), (uint8_t)(6), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)8, (uint8_t)8, (uint8_t)8);  // #363
        SetMaskNorm();  // #363
        ResetMask();  // #363
        PipeBarrier<PIPE_V>();  // c220: V-V hazard #364
        SetMaskCount();  // #364
        SetVectorMask(384);  // #364
        vmuls(view_81.ptr(), view_79.ptr(), (float)(4097.0f), (uint8_t)(6), (uint16_t)1, (uint16_t)1, (uint16_t)8, (uint16_t)8);  // #364
        SetMaskNorm();  // #364
        ResetMask();  // #364
        PipeBarrier<PIPE_V>();  // c220: V-V hazard #365
        SetMaskCount();  // #365
        SetVectorMask(384);  // #365
        vmuls(view_83.ptr(), view_80.ptr(), (float)(4097.0f), (uint8_t)(6), (uint16_t)1, (uint16_t)1, (uint16_t)8, (uint16_t)8);  // #365
        SetMaskNorm();  // #365
        ResetMask();  // #365
        PipeBarrier<PIPE_V>();  // #366
        SetMaskCount();  // #367
        SetVectorMask(384);  // #367
        vsub(view_82.ptr(), view_81.ptr(), view_79.ptr(), (uint8_t)(6), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)8, (uint8_t)8, (uint8_t)8);  // #367
        SetMaskNorm();  // #367
        ResetMask();  // #367
        PipeBarrier<PIPE_V>();  // c220: V-V hazard #368
        SetMaskCount();  // #368
        SetVectorMask(384);  // #368
        vsub(view_84.ptr(), view_83.ptr(), view_80.ptr(), (uint8_t)(6), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)8, (uint8_t)8, (uint8_t)8);  // #368
        SetMaskNorm();  // #368
        ResetMask();  // #368
        PipeBarrier<PIPE_V>();  // #369
        SetMaskCount();  // #370
        SetVectorMask(384);  // #370
        vsub(view_81.ptr(), view_81.ptr(), view_82.ptr(), (uint8_t)(6), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)8, (uint8_t)8, (uint8_t)8);  // #370
        SetMaskNorm();  // #370
        ResetMask();  // #370
        PipeBarrier<PIPE_V>();  // c220: V-V hazard #371
        SetMaskCount();  // #371
        SetVectorMask(384);  // #371
        vsub(view_83.ptr(), view_83.ptr(), view_84.ptr(), (uint8_t)(6), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)8, (uint8_t)8, (uint8_t)8);  // #371
        SetMaskNorm();  // #371
        ResetMask();  // #371
        PipeBarrier<PIPE_V>();  // #372
        SetMaskCount();  // #373
        SetVectorMask(384);  // #373
        vsub(view_82.ptr(), view_79.ptr(), view_81.ptr(), (uint8_t)(6), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)8, (uint8_t)8, (uint8_t)8);  // #373
        SetMaskNorm();  // #373
        ResetMask();  // #373
        PipeBarrier<PIPE_V>();  // c220: V-V hazard #374
        SetMaskCount();  // #374
        SetVectorMask(384);  // #374
        vsub(view_84.ptr(), view_80.ptr(), view_83.ptr(), (uint8_t)(6), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)8, (uint8_t)8, (uint8_t)8);  // #374
        SetMaskNorm();  // #374
        ResetMask();  // #374
        PipeBarrier<PIPE_V>();  // #375
        SetMaskCount();  // #376
        SetVectorMask(384);  // #376
        vmul(view_85.ptr(), view_81.ptr(), view_83.ptr(), (uint8_t)(6), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)8, (uint8_t)8, (uint8_t)8);  // #376
        SetMaskNorm();  // #376
        ResetMask();  // #376
        PipeBarrier<PIPE_V>();  // c220: V-V hazard #377
        SetMaskCount();  // #377
        SetVectorMask(384);  // #377
        vmul(view_86.ptr(), view_82.ptr(), view_83.ptr(), (uint8_t)(6), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)8, (uint8_t)8, (uint8_t)8);  // #377
        SetMaskNorm();  // #377
        ResetMask();  // #377
        PipeBarrier<PIPE_V>();  // c220: V-V hazard #378
        SetMaskCount();  // #378
        SetVectorMask(384);  // #378
        vmul(view_87.ptr(), view_81.ptr(), view_84.ptr(), (uint8_t)(6), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)8, (uint8_t)8, (uint8_t)8);  // #378
        SetMaskNorm();  // #378
        ResetMask();  // #378
        PipeBarrier<PIPE_V>();  // c220: V-V hazard #379
        SetMaskCount();  // #379
        SetVectorMask(384);  // #379
        vmul(view_88.ptr(), view_82.ptr(), view_84.ptr(), (uint8_t)(6), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)8, (uint8_t)8, (uint8_t)8);  // #379
        SetMaskNorm();  // #379
        ResetMask();  // #379
        PipeBarrier<PIPE_V>();  // #380
        SetMaskCount();  // #381
        SetVectorMask(384);  // #381
        vsub(view_78.ptr(), view_77.ptr(), view_85.ptr(), (uint8_t)(6), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)8, (uint8_t)8, (uint8_t)8);  // #381
        SetMaskNorm();  // #381
        ResetMask();  // #381
        PipeBarrier<PIPE_V>();  // #382
        SetMaskCount();  // #383
        SetVectorMask(384);  // #383
        vsub(view_78.ptr(), view_78.ptr(), view_86.ptr(), (uint8_t)(6), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)8, (uint8_t)8, (uint8_t)8);  // #383
        SetMaskNorm();  // #383
        ResetMask();  // #383
        PipeBarrier<PIPE_V>();  // #384
        SetMaskCount();  // #385
        SetVectorMask(384);  // #385
        vsub(view_78.ptr(), view_78.ptr(), view_87.ptr(), (uint8_t)(6), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)8, (uint8_t)8, (uint8_t)8);  // #385
        SetMaskNorm();  // #385
        ResetMask();  // #385
        PipeBarrier<PIPE_V>();  // #386
        SetMaskCount();  // #387
        SetVectorMask(384);  // #387
        vsub(view_78.ptr(), view_88.ptr(), view_78.ptr(), (uint8_t)(6), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)8, (uint8_t)8, (uint8_t)8);  // #387
        SetMaskNorm();  // #387
        ResetMask();  // #387
        PipeBarrier<PIPE_V>();  // #388
        const Tensor<float, Position::UB> view_89 = work[384];  // #389
        const Tensor<float, Position::UB> view_90 = work[1536];  // #390
        const Tensor<float, Position::UB> view_91 = coordinates[384];  // #391
        const Tensor<float, Position::UB> view_92 = camera_coefficients[384];  // #392
        const Tensor<float, Position::UB> view_93 = work[4224];  // #393
        const Tensor<float, Position::UB> view_94 = work[4608];  // #394
        const Tensor<float, Position::UB> view_95 = work[4992];  // #395
        const Tensor<float, Position::UB> view_96 = work[5376];  // #396
        const Tensor<float, Position::UB> view_97 = work[5760];  // #397
        const Tensor<float, Position::UB> view_98 = work[6144];  // #398
        const Tensor<float, Position::UB> view_99 = work[6528];  // #399
        const Tensor<float, Position::UB> view_100 = work[6912];  // #400
        SetMaskCount();  // #401
        SetVectorMask(384);  // #401
        vmul(view_89.ptr(), view_91.ptr(), view_92.ptr(), (uint8_t)(6), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)8, (uint8_t)8, (uint8_t)8);  // #401
        SetMaskNorm();  // #401
        ResetMask();  // #401
        PipeBarrier<PIPE_V>();  // c220: V-V hazard #402
        SetMaskCount();  // #402
        SetVectorMask(384);  // #402
        vmuls(view_93.ptr(), view_91.ptr(), (float)(4097.0f), (uint8_t)(6), (uint16_t)1, (uint16_t)1, (uint16_t)8, (uint16_t)8);  // #402
        SetMaskNorm();  // #402
        ResetMask();  // #402
        PipeBarrier<PIPE_V>();  // c220: V-V hazard #403
        SetMaskCount();  // #403
        SetVectorMask(384);  // #403
        vmuls(view_95.ptr(), view_92.ptr(), (float)(4097.0f), (uint8_t)(6), (uint16_t)1, (uint16_t)1, (uint16_t)8, (uint16_t)8);  // #403
        SetMaskNorm();  // #403
        ResetMask();  // #403
        PipeBarrier<PIPE_V>();  // #404
        SetMaskCount();  // #405
        SetVectorMask(384);  // #405
        vsub(view_94.ptr(), view_93.ptr(), view_91.ptr(), (uint8_t)(6), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)8, (uint8_t)8, (uint8_t)8);  // #405
        SetMaskNorm();  // #405
        ResetMask();  // #405
        PipeBarrier<PIPE_V>();  // c220: V-V hazard #406
        SetMaskCount();  // #406
        SetVectorMask(384);  // #406
        vsub(view_96.ptr(), view_95.ptr(), view_92.ptr(), (uint8_t)(6), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)8, (uint8_t)8, (uint8_t)8);  // #406
        SetMaskNorm();  // #406
        ResetMask();  // #406
        PipeBarrier<PIPE_V>();  // #407
        SetMaskCount();  // #408
        SetVectorMask(384);  // #408
        vsub(view_93.ptr(), view_93.ptr(), view_94.ptr(), (uint8_t)(6), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)8, (uint8_t)8, (uint8_t)8);  // #408
        SetMaskNorm();  // #408
        ResetMask();  // #408
        PipeBarrier<PIPE_V>();  // c220: V-V hazard #409
        SetMaskCount();  // #409
        SetVectorMask(384);  // #409
        vsub(view_95.ptr(), view_95.ptr(), view_96.ptr(), (uint8_t)(6), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)8, (uint8_t)8, (uint8_t)8);  // #409
        SetMaskNorm();  // #409
        ResetMask();  // #409
        PipeBarrier<PIPE_V>();  // #410
        SetMaskCount();  // #411
        SetVectorMask(384);  // #411
        vsub(view_94.ptr(), view_91.ptr(), view_93.ptr(), (uint8_t)(6), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)8, (uint8_t)8, (uint8_t)8);  // #411
        SetMaskNorm();  // #411
        ResetMask();  // #411
        PipeBarrier<PIPE_V>();  // c220: V-V hazard #412
        SetMaskCount();  // #412
        SetVectorMask(384);  // #412
        vsub(view_96.ptr(), view_92.ptr(), view_95.ptr(), (uint8_t)(6), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)8, (uint8_t)8, (uint8_t)8);  // #412
        SetMaskNorm();  // #412
        ResetMask();  // #412
        PipeBarrier<PIPE_V>();  // #413
        SetMaskCount();  // #414
        SetVectorMask(384);  // #414
        vmul(view_97.ptr(), view_93.ptr(), view_95.ptr(), (uint8_t)(6), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)8, (uint8_t)8, (uint8_t)8);  // #414
        SetMaskNorm();  // #414
        ResetMask();  // #414
        PipeBarrier<PIPE_V>();  // c220: V-V hazard #415
        SetMaskCount();  // #415
        SetVectorMask(384);  // #415
        vmul(view_98.ptr(), view_94.ptr(), view_95.ptr(), (uint8_t)(6), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)8, (uint8_t)8, (uint8_t)8);  // #415
        SetMaskNorm();  // #415
        ResetMask();  // #415
        PipeBarrier<PIPE_V>();  // c220: V-V hazard #416
        SetMaskCount();  // #416
        SetVectorMask(384);  // #416
        vmul(view_99.ptr(), view_93.ptr(), view_96.ptr(), (uint8_t)(6), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)8, (uint8_t)8, (uint8_t)8);  // #416
        SetMaskNorm();  // #416
        ResetMask();  // #416
        PipeBarrier<PIPE_V>();  // c220: V-V hazard #417
        SetMaskCount();  // #417
        SetVectorMask(384);  // #417
        vmul(view_100.ptr(), view_94.ptr(), view_96.ptr(), (uint8_t)(6), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)8, (uint8_t)8, (uint8_t)8);  // #417
        SetMaskNorm();  // #417
        ResetMask();  // #417
        PipeBarrier<PIPE_V>();  // #418
        SetMaskCount();  // #419
        SetVectorMask(384);  // #419
        vsub(view_90.ptr(), view_89.ptr(), view_97.ptr(), (uint8_t)(6), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)8, (uint8_t)8, (uint8_t)8);  // #419
        SetMaskNorm();  // #419
        ResetMask();  // #419
        PipeBarrier<PIPE_V>();  // #420
        SetMaskCount();  // #421
        SetVectorMask(384);  // #421
        vsub(view_90.ptr(), view_90.ptr(), view_98.ptr(), (uint8_t)(6), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)8, (uint8_t)8, (uint8_t)8);  // #421
        SetMaskNorm();  // #421
        ResetMask();  // #421
        PipeBarrier<PIPE_V>();  // #422
        SetMaskCount();  // #423
        SetVectorMask(384);  // #423
        vsub(view_90.ptr(), view_90.ptr(), view_99.ptr(), (uint8_t)(6), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)8, (uint8_t)8, (uint8_t)8);  // #423
        SetMaskNorm();  // #423
        ResetMask();  // #423
        PipeBarrier<PIPE_V>();  // #424
        SetMaskCount();  // #425
        SetVectorMask(384);  // #425
        vsub(view_90.ptr(), view_100.ptr(), view_90.ptr(), (uint8_t)(6), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)8, (uint8_t)8, (uint8_t)8);  // #425
        SetMaskNorm();  // #425
        ResetMask();  // #425
        PipeBarrier<PIPE_V>();  // #426
        const Tensor<float, Position::UB> view_101 = work[768];  // #427
        const Tensor<float, Position::UB> view_102 = work[1920];  // #428
        const Tensor<float, Position::UB> view_103 = coordinates[768];  // #429
        const Tensor<float, Position::UB> view_104 = camera_coefficients[768];  // #430
        const Tensor<float, Position::UB> view_105 = work[4224];  // #431
        const Tensor<float, Position::UB> view_106 = work[4608];  // #432
        const Tensor<float, Position::UB> view_107 = work[4992];  // #433
        const Tensor<float, Position::UB> view_108 = work[5376];  // #434
        const Tensor<float, Position::UB> view_109 = work[5760];  // #435
        const Tensor<float, Position::UB> view_npub = work[6144];  // #436
        const Tensor<float, Position::UB> view_111 = work[6528];  // #437
        const Tensor<float, Position::UB> view_112 = work[6912];  // #438
        SetMaskCount();  // #439
        SetVectorMask(384);  // #439
        vmul(view_101.ptr(), view_103.ptr(), view_104.ptr(), (uint8_t)(6), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)8, (uint8_t)8, (uint8_t)8);  // #439
        SetMaskNorm();  // #439
        ResetMask();  // #439
        PipeBarrier<PIPE_V>();  // c220: V-V hazard #440
        SetMaskCount();  // #440
        SetVectorMask(384);  // #440
        vmuls(view_105.ptr(), view_103.ptr(), (float)(4097.0f), (uint8_t)(6), (uint16_t)1, (uint16_t)1, (uint16_t)8, (uint16_t)8);  // #440
        SetMaskNorm();  // #440
        ResetMask();  // #440
        PipeBarrier<PIPE_V>();  // c220: V-V hazard #441
        SetMaskCount();  // #441
        SetVectorMask(384);  // #441
        vmuls(view_107.ptr(), view_104.ptr(), (float)(4097.0f), (uint8_t)(6), (uint16_t)1, (uint16_t)1, (uint16_t)8, (uint16_t)8);  // #441
        SetMaskNorm();  // #441
        ResetMask();  // #441
        PipeBarrier<PIPE_V>();  // #442
        SetMaskCount();  // #443
        SetVectorMask(384);  // #443
        vsub(view_106.ptr(), view_105.ptr(), view_103.ptr(), (uint8_t)(6), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)8, (uint8_t)8, (uint8_t)8);  // #443
        SetMaskNorm();  // #443
        ResetMask();  // #443
        PipeBarrier<PIPE_V>();  // c220: V-V hazard #444
        SetMaskCount();  // #444
        SetVectorMask(384);  // #444
        vsub(view_108.ptr(), view_107.ptr(), view_104.ptr(), (uint8_t)(6), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)8, (uint8_t)8, (uint8_t)8);  // #444
        SetMaskNorm();  // #444
        ResetMask();  // #444
        PipeBarrier<PIPE_V>();  // #445
        SetMaskCount();  // #446
        SetVectorMask(384);  // #446
        vsub(view_105.ptr(), view_105.ptr(), view_106.ptr(), (uint8_t)(6), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)8, (uint8_t)8, (uint8_t)8);  // #446
        SetMaskNorm();  // #446
        ResetMask();  // #446
        PipeBarrier<PIPE_V>();  // c220: V-V hazard #447
        SetMaskCount();  // #447
        SetVectorMask(384);  // #447
        vsub(view_107.ptr(), view_107.ptr(), view_108.ptr(), (uint8_t)(6), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)8, (uint8_t)8, (uint8_t)8);  // #447
        SetMaskNorm();  // #447
        ResetMask();  // #447
        PipeBarrier<PIPE_V>();  // #448
        SetMaskCount();  // #449
        SetVectorMask(384);  // #449
        vsub(view_106.ptr(), view_103.ptr(), view_105.ptr(), (uint8_t)(6), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)8, (uint8_t)8, (uint8_t)8);  // #449
        SetMaskNorm();  // #449
        ResetMask();  // #449
        PipeBarrier<PIPE_V>();  // c220: V-V hazard #450
        SetMaskCount();  // #450
        SetVectorMask(384);  // #450
        vsub(view_108.ptr(), view_104.ptr(), view_107.ptr(), (uint8_t)(6), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)8, (uint8_t)8, (uint8_t)8);  // #450
        SetMaskNorm();  // #450
        ResetMask();  // #450
        PipeBarrier<PIPE_V>();  // #451
        SetMaskCount();  // #452
        SetVectorMask(384);  // #452
        vmul(view_109.ptr(), view_105.ptr(), view_107.ptr(), (uint8_t)(6), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)8, (uint8_t)8, (uint8_t)8);  // #452
        SetMaskNorm();  // #452
        ResetMask();  // #452
        PipeBarrier<PIPE_V>();  // c220: V-V hazard #453
        SetMaskCount();  // #453
        SetVectorMask(384);  // #453
        vmul(view_npub.ptr(), view_106.ptr(), view_107.ptr(), (uint8_t)(6), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)8, (uint8_t)8, (uint8_t)8);  // #453
        SetMaskNorm();  // #453
        ResetMask();  // #453
        PipeBarrier<PIPE_V>();  // c220: V-V hazard #454
        SetMaskCount();  // #454
        SetVectorMask(384);  // #454
        vmul(view_111.ptr(), view_105.ptr(), view_108.ptr(), (uint8_t)(6), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)8, (uint8_t)8, (uint8_t)8);  // #454
        SetMaskNorm();  // #454
        ResetMask();  // #454
        PipeBarrier<PIPE_V>();  // c220: V-V hazard #455
        SetMaskCount();  // #455
        SetVectorMask(384);  // #455
        vmul(view_112.ptr(), view_106.ptr(), view_108.ptr(), (uint8_t)(6), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)8, (uint8_t)8, (uint8_t)8);  // #455
        SetMaskNorm();  // #455
        ResetMask();  // #455
        PipeBarrier<PIPE_V>();  // #456
        SetMaskCount();  // #457
        SetVectorMask(384);  // #457
        vsub(view_102.ptr(), view_101.ptr(), view_109.ptr(), (uint8_t)(6), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)8, (uint8_t)8, (uint8_t)8);  // #457
        SetMaskNorm();  // #457
        ResetMask();  // #457
        PipeBarrier<PIPE_V>();  // #458
        SetMaskCount();  // #459
        SetVectorMask(384);  // #459
        vsub(view_102.ptr(), view_102.ptr(), view_npub.ptr(), (uint8_t)(6), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)8, (uint8_t)8, (uint8_t)8);  // #459
        SetMaskNorm();  // #459
        ResetMask();  // #459
        PipeBarrier<PIPE_V>();  // #460
        SetMaskCount();  // #461
        SetVectorMask(384);  // #461
        vsub(view_102.ptr(), view_102.ptr(), view_111.ptr(), (uint8_t)(6), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)8, (uint8_t)8, (uint8_t)8);  // #461
        SetMaskNorm();  // #461
        ResetMask();  // #461
        PipeBarrier<PIPE_V>();  // #462
        SetMaskCount();  // #463
        SetVectorMask(384);  // #463
        vsub(view_102.ptr(), view_112.ptr(), view_102.ptr(), (uint8_t)(6), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)8, (uint8_t)8, (uint8_t)8);  // #463
        SetMaskNorm();  // #463
        ResetMask();  // #463
        PipeBarrier<PIPE_V>();  // #464
        const Tensor<float, Position::UB> view_113 = work[3456];  // #465
        const Tensor<float, Position::UB> view_114 = work[3840];  // #466
        const Tensor<float, Position::UB> view_115 = work[2304];  // #467
        const Tensor<float, Position::UB> view_116 = work[2688];  // #468
        const Tensor<float, Position::UB> view_117 = work;  // #469
        const Tensor<float, Position::UB> view_118 = work[384];  // #470
        SetMaskCount();  // #471
        SetVectorMask(384);  // #471
        vadd(view_115.ptr(), view_117.ptr(), view_118.ptr(), (uint8_t)(6), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)8, (uint8_t)8, (uint8_t)8);  // #471
        SetMaskNorm();  // #471
        ResetMask();  // #471
        PipeBarrier<PIPE_V>();  // #472
        SetMaskCount();  // #473
        SetVectorMask(384);  // #473
        vsub(view_114.ptr(), view_115.ptr(), view_117.ptr(), (uint8_t)(6), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)8, (uint8_t)8, (uint8_t)8);  // #473
        SetMaskNorm();  // #473
        ResetMask();  // #473
        PipeBarrier<PIPE_V>();  // #474
        SetMaskCount();  // #475
        SetVectorMask(384);  // #475
        vsub(view_113.ptr(), view_115.ptr(), view_114.ptr(), (uint8_t)(6), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)8, (uint8_t)8, (uint8_t)8);  // #475
        SetMaskNorm();  // #475
        ResetMask();  // #475
        PipeBarrier<PIPE_V>();  // c220: V-V hazard #476
        SetMaskCount();  // #476
        SetVectorMask(384);  // #476
        vsub(view_114.ptr(), view_118.ptr(), view_114.ptr(), (uint8_t)(6), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)8, (uint8_t)8, (uint8_t)8);  // #476
        SetMaskNorm();  // #476
        ResetMask();  // #476
        PipeBarrier<PIPE_V>();  // #477
        SetMaskCount();  // #478
        SetVectorMask(384);  // #478
        vsub(view_113.ptr(), view_117.ptr(), view_113.ptr(), (uint8_t)(6), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)8, (uint8_t)8, (uint8_t)8);  // #478
        SetMaskNorm();  // #478
        ResetMask();  // #478
        PipeBarrier<PIPE_V>();  // #479
        SetMaskCount();  // #480
        SetVectorMask(384);  // #480
        vadd(view_116.ptr(), view_113.ptr(), view_114.ptr(), (uint8_t)(6), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)8, (uint8_t)8, (uint8_t)8);  // #480
        SetMaskNorm();  // #480
        ResetMask();  // #480
        PipeBarrier<PIPE_V>();  // #481
        const Tensor<float, Position::UB> view_119 = work[3072];  // #482
        const Tensor<float, Position::UB> view_120 = work[2304];  // #483
        const Tensor<float, Position::UB> view_121 = work[768];  // #484
        SetMaskCount();  // #485
        SetVectorMask(384);  // #485
        vadd(view_76.ptr(), view_120.ptr(), view_121.ptr(), (uint8_t)(6), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)8, (uint8_t)8, (uint8_t)8);  // #485
        SetMaskNorm();  // #485
        ResetMask();  // #485
        PipeBarrier<PIPE_V>();  // #486
        SetMaskCount();  // #487
        SetVectorMask(384);  // #487
        vsub(view_114.ptr(), view_76.ptr(), view_120.ptr(), (uint8_t)(6), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)8, (uint8_t)8, (uint8_t)8);  // #487
        SetMaskNorm();  // #487
        ResetMask();  // #487
        PipeBarrier<PIPE_V>();  // #488
        SetMaskCount();  // #489
        SetVectorMask(384);  // #489
        vsub(view_113.ptr(), view_76.ptr(), view_114.ptr(), (uint8_t)(6), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)8, (uint8_t)8, (uint8_t)8);  // #489
        SetMaskNorm();  // #489
        ResetMask();  // #489
        PipeBarrier<PIPE_V>();  // c220: V-V hazard #490
        SetMaskCount();  // #490
        SetVectorMask(384);  // #490
        vsub(view_114.ptr(), view_121.ptr(), view_114.ptr(), (uint8_t)(6), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)8, (uint8_t)8, (uint8_t)8);  // #490
        SetMaskNorm();  // #490
        ResetMask();  // #490
        PipeBarrier<PIPE_V>();  // #491
        SetMaskCount();  // #492
        SetVectorMask(384);  // #492
        vsub(view_113.ptr(), view_120.ptr(), view_113.ptr(), (uint8_t)(6), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)8, (uint8_t)8, (uint8_t)8);  // #492
        SetMaskNorm();  // #492
        ResetMask();  // #492
        PipeBarrier<PIPE_V>();  // #493
        SetMaskCount();  // #494
        SetVectorMask(384);  // #494
        vadd(view_119.ptr(), view_113.ptr(), view_114.ptr(), (uint8_t)(6), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)8, (uint8_t)8, (uint8_t)8);  // #494
        SetMaskNorm();  // #494
        ResetMask();  // #494
        PipeBarrier<PIPE_V>();  // #495
        const Tensor<float, Position::UB> correction_1 = work[1152];  // #496
        const Tensor<float, Position::UB> view_122 = work[1536];  // #497
        SetMaskCount();  // #498
        SetVectorMask(384);  // #498
        vadd(correction_1.ptr(), correction_1.ptr(), view_122.ptr(), (uint8_t)(6), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)8, (uint8_t)8, (uint8_t)8);  // #498
        SetMaskNorm();  // #498
        ResetMask();  // #498
        const Tensor<float, Position::UB> view_123 = work[2688];  // #499
        const Tensor<float, Position::UB> view_124 = work[2688];  // #500
        const Tensor<float, Position::UB> view_125 = work[3072];  // #501
        PipeBarrier<PIPE_V>();  // c220: V-V hazard #502
        SetMaskCount();  // #502
        SetVectorMask(384);  // #502
        vadd(view_123.ptr(), view_124.ptr(), view_125.ptr(), (uint8_t)(6), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)8, (uint8_t)8, (uint8_t)8);  // #502
        SetMaskNorm();  // #502
        ResetMask();  // #502
        PipeBarrier<PIPE_V>();  // #503
        const Tensor<float, Position::UB> view_126 = work[1920];  // #504
        SetMaskCount();  // #505
        SetVectorMask(384);  // #505
        vadd(correction_1.ptr(), correction_1.ptr(), view_126.ptr(), (uint8_t)(6), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)8, (uint8_t)8, (uint8_t)8);  // #505
        SetMaskNorm();  // #505
        ResetMask();  // #505
        PipeBarrier<PIPE_V>();  // #506
        const Tensor<float, Position::UB> view_127 = work[2688];  // #507
        SetMaskCount();  // #508
        SetVectorMask(384);  // #508
        vadd(correction_1.ptr(), view_127.ptr(), correction_1.ptr(), (uint8_t)(6), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)8, (uint8_t)8, (uint8_t)8);  // #508
        SetMaskNorm();  // #508
        ResetMask();  // #508
        PipeBarrier<PIPE_V>();  // #509
        SetMaskCount();  // #510
        SetVectorMask(384);  // #510
        vadd(view_76.ptr(), view_76.ptr(), correction_1.ptr(), (uint8_t)(6), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)8, (uint8_t)8, (uint8_t)8);  // #510
        SetMaskNorm();  // #510
        ResetMask();  // #510
        PipeBarrier<PIPE_V>();  // #511
        PipeBarrier<PIPE_ALL>();  // #512
        const GMTensor<float> view_128 = camera_vertices[((view * vertex_pitch) + mul_5)];  // #515 #513 #514
        ub_to_gm_pad(view_128, packed, 1, mul_6 * 4, 0, 0);  // #543 #516
        PipeBarrier<PIPE_ALL>();  // #517
    }
    return;  // #520
}
