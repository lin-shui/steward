#pragma once
#include "tensorutils_cce.h"
using namespace ascrip;

__aicore__ inline void robo_twin_batch_transform_vertices_vec(GM_ADDR vertices_, GM_ADDR entities_, GM_ADDR poses_, GM_ADDR world_from_camera_, GM_ADDR camera_offsets_, GM_ADDR camera_vertices_, GM_ADDR world_vertices_, int32_t vertex_count, int32_t vertex_words, int32_t pose_count, int32_t vertex_pitch, int32_t views, GM_ADDR workspace)
{
    GMTensor<float> vertices((__gm__ float*)vertices_);
    GMTensor<int64_t> entities((__gm__ int64_t*)entities_);
    GMTensor<float> poses((__gm__ float*)poses_);
    GMTensor<float> world_from_camera((__gm__ float*)world_from_camera_);
    GMTensor<float> camera_offsets((__gm__ float*)camera_offsets_);
    GMTensor<float> camera_vertices((__gm__ float*)camera_vertices_);
    GMTensor<float> world_vertices((__gm__ float*)world_vertices_);
    SetAtomicNone();
    ResetMask();
    SetMaskNorm();
    const int32_t vec_id = GetVecIdx();  // #1
    const int32_t vec_count = GetVecNum();  // #2
    const Tensor<float, Position::UB> packed((uint64_t)(0));  // #3
    const Tensor<uint32_t, Position::UB> coordinate_offsets((uint64_t)(1536));  // #4
    const Tensor<uint32_t, Position::UB> pose_offsets((uint64_t)(3072));  // #5
    const Tensor<int64_t, Position::UB> entity_ids((uint64_t)(4608));  // #6
    const Tensor<float, Position::UB> pose_cache((uint64_t)(5632));  // #7
    const Tensor<float, Position::UB> camera_pose((uint64_t)(38400));  // #8
    const Tensor<float, Position::UB> coordinates((uint64_t)(38464));  // #9
    const Tensor<float, Position::UB> object_coefficients((uint64_t)(43072));  // #10
    const Tensor<float, Position::UB> camera_coefficients((uint64_t)(49216));  // #11
    const Tensor<float, Position::UB> work((uint64_t)(67648));  // #12
    if (pose_count <= 512) {  // #13 #16
        const Tensor<float, Position::UB> view = pose_cache;  // #14
        gm_to_ub_pad(view, poses, pose_count, 64, 0, 0);  // #15
    }
    for (int32_t word = 0; word < 384; word += 1) {  // #378
        coordinate_offsets.store(word, (uint32_t)((uint32_t)((word / 3) * 12)));  // #17 #18 #19 #21
        pose_offsets.store(word, (uint32_t)((uint32_t)((word % 3) * 4)));  // #22 #23 #24 #26
    }
    PipeBarrier<PIPE_ALL>();  // #29
    const Tensor<float, Position::UB> translation((uint64_t)(121408));  // #30
    for (int32_t view_1 = 0; view_1 < views; view_1 += 1) {  // #379
        const GMTensor<float> view_2 = world_from_camera[(view_1 * 16)];  // #31
        gm_to_ub_pad(camera_pose, view_2, 1, 64, 0, 0);  // #32
        const GMTensor<float> view_3 = camera_offsets[(view_1 * 8)];  // #33
        gm_to_ub_pad(translation, view_3, 1, 32, 0, 0);  // #34
        PipeBarrier<PIPE_ALL>();  // #35
        const Tensor<float, Position::UB> view_4 = camera_coefficients[((4 * view_1) * 384)];  // #36 #38
        ResetMask();  // #39
        vgather((__ubuf__ uint32_t*)(view_4.ptr()), pose_offsets.ptr(), (uint32_t)((uint64_t)(camera_pose.ptr()) + (uint64_t)(0)), (uint16_t)8, (uint8_t)(6));  // #39
        const Tensor<float, Position::UB> view_5 = camera_coefficients[(((4 * view_1) + 1) * 384)];  // #40 #41 #42
        PipeBarrier<PIPE_V>();  // c220: V-V hazard #43
        ResetMask();  // #43
        vgather((__ubuf__ uint32_t*)(view_5.ptr()), pose_offsets.ptr(), (uint32_t)((uint64_t)(camera_pose.ptr()) + (uint64_t)(16)), (uint16_t)8, (uint8_t)(6));  // #43
        const Tensor<float, Position::UB> view_6 = camera_coefficients[(((4 * view_1) + 2) * 384)];  // #44 #45 #46
        PipeBarrier<PIPE_V>();  // c220: V-V hazard #47
        ResetMask();  // #47
        vgather((__ubuf__ uint32_t*)(view_6.ptr()), pose_offsets.ptr(), (uint32_t)((uint64_t)(camera_pose.ptr()) + (uint64_t)(32)), (uint16_t)8, (uint8_t)(6));  // #47
        const Tensor<float, Position::UB> view_7 = camera_coefficients[(((4 * view_1) + 3) * 384)];  // #48 #49 #50
        PipeBarrier<PIPE_V>();  // c220: V-V hazard #51
        ResetMask();  // #51
        vgather((__ubuf__ uint32_t*)(view_7.ptr()), pose_offsets.ptr(), (uint32_t)((uint64_t)(translation.ptr()) + (uint64_t)(0)), (uint16_t)8, (uint8_t)(6));  // #51
        PipeBarrier<PIPE_ALL>();  // #52
    }
    PipeBarrier<PIPE_ALL>();  // #55
    const Tensor<uint32_t, Position::UB> entity_offsets((uint64_t)(121440));  // #56
    const Tensor<int32_t, Position::UB> axis_offsets((uint64_t)(122976));  // #57
    const Tensor<int32_t, Position::UB> entity_words = entity_ids.as<int32_t>();  // #58
    const Tensor<int32_t, Position::UB> row_offsets = pose_offsets.as<int32_t>();  // #59
    for (int32_t word_1 = 0; word_1 < 384; word_1 += 1) {  // #380
        entity_offsets.store(word_1, (uint32_t)((uint32_t)((word_1 / 3) * 8)));  // #60 #61 #62 #64
        axis_offsets.store(word_1, (int32_t)((word_1 % 3) * 16));  // #65 #66 #68
    }
    PipeBarrier<PIPE_ALL>();  // #71
    const int32_t mul_8 = vec_id * 128;  // #72
    const int32_t mul_9 = vec_count * 128;  // #73
    for (int32_t base = mul_8; base < vertex_count; base += mul_9) {  // #398
        const int32_t valid = Min(128, vertex_count - base);  // #74 #75
        const int32_t mul_10 = 3 * base;  // #76
        const int32_t mul_11 = 3 * valid;  // #77
        if (valid < 128) {  // #78 #82
            PipeBarrier<PIPE_V>();  // c220: V-V hazard #79
            SetMaskCount();  // #79
            SetVectorMask(384);  // #79
            vector_dup(packed.ptr(), (float)(0.0f), (uint8_t)(6), (uint16_t)1, 1, (uint8_t)8, 0);  // #79
            SetMaskNorm();  // #79
            ResetMask();  // #79
            SetMaskCount();  // #80
            SetVectorMask(256);  // #80
            vector_dup(entity_words.ptr(), (int32_t)(0), (uint8_t)(4), (uint16_t)1, 1, (uint8_t)8, 0);  // #80
            SetMaskNorm();  // #80
            ResetMask();  // #80
            PipeBarrier<PIPE_ALL>();  // #81
        }
        const GMTensor<float> view_8 = vertices[mul_10];  // #85 #83 #84
        gm_to_ub_pad(packed, view_8, 1, mul_11 * 4, 0, 0);  // #399 #86
        const GMTensor<int64_t> view_9 = entities[base];  // #89
        gm_to_ub_pad(entity_ids, view_9, 1, valid * 8, 0, 0);  // #400 #90
        PipeBarrier<PIPE_ALL>();  // #91
        if (pose_count <= 512) {  // #92 #136
            ResetMask();  // #93
            vgather((__ubuf__ uint32_t*)(row_offsets.ptr()), entity_offsets.ptr(), (uint32_t)((uint64_t)(entity_words.ptr()) + (uint64_t)(0)), (uint16_t)8, (uint8_t)(6));  // #93
            PipeBarrier<PIPE_V>();  // #94
            SetMaskCount();  // #95
            SetVectorMask(384);  // #95
            vmuls(row_offsets.ptr(), row_offsets.ptr(), (int32_t)(64), (uint8_t)(6), (uint16_t)1, (uint16_t)1, (uint16_t)8, (uint16_t)8);  // #95
            SetMaskNorm();  // #95
            ResetMask();  // #95
            PipeBarrier<PIPE_V>();  // #96
            SetMaskCount();  // #97
            SetVectorMask(384);  // #97
            vadd(row_offsets.ptr(), row_offsets.ptr(), axis_offsets.ptr(), (uint8_t)(6), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)8, (uint8_t)8, (uint8_t)8);  // #97
            SetMaskNorm();  // #97
            ResetMask();  // #97
        } else {
            int32_t cached_3_state = -1;  // #381
            int32_t previous_2_state = -1;  // #382
            for (int32_t lane = 0; lane < valid; lane += 1) {  // #395
                const int32_t cached_carry = (int32_t)(cached_3_state);  // #383
                const int32_t previous_carry = (int32_t)(previous_2_state);  // #384
                const int32_t entity = (int32_t)(entity_ids.load(lane));  // #101 #102
                const bool cmp_3 = entity != previous_carry;  // #103
                int32_t cached_2_state = 0;  // #385
                int32_t previous_1_state = 0;  // #386
                if (cmp_3) {  // #114
                    const int32_t cached_1 = cached_carry + 1;  // #104
                    const Tensor<float, Position::UB> view_10 = pose_cache[(cached_1 * 16)];  // #107
                    const GMTensor<float> view_11 = poses[(entity * 16)];  // #110
                    gm_to_ub_pad(view_10, view_11, 1, 64, 0, 0);  // #111
                    cached_2_state = cached_1;  // #387
                    previous_1_state = entity;  // #388
                } else {
                    cached_2_state = cached_carry;  // #389
                    previous_1_state = previous_carry;  // #390
                }
                const int32_t cached_2 = (int32_t)(cached_2_state);  // #391
                const int32_t previous_1 = (int32_t)(previous_1_state);  // #392
                const int32_t base_1 = cached_2 * 64;  // #115
                const int32_t mul_12 = 3 * lane;  // #118
                pose_offsets.store(mul_12, (uint32_t)((uint32_t)(base_1)));  // #117 #121
                pose_offsets.store(mul_12 + 1, (uint32_t)((uint32_t)(base_1 + 16)));  // #125 #122 #123 #127
                pose_offsets.store(mul_12 + 2, (uint32_t)((uint32_t)(base_1 + 32)));  // #131 #128 #129 #133
                cached_3_state = cached_2;  // #393
                previous_2_state = previous_1;  // #394
            }
        }
        if (valid < 128) {  // #137 #139
            PipeBarrier<PIPE_ALL>();  // #138
        }
        for (int32_t lane_1 = valid; lane_1 < 128; lane_1 += 1) {  // #396
            const int32_t mul_15 = 3 * lane_1;  // #141
            pose_offsets.store(mul_15, (uint32_t)(0U));  // #144
            pose_offsets.store(mul_15 + 1, (uint32_t)(16U));  // #147 #149
            pose_offsets.store(mul_15 + 2, (uint32_t)(32U));  // #152 #154
        }
        PipeBarrier<PIPE_ALL>();  // #157
        const Tensor<float, Position::UB> view_12 = coordinates;  // #158
        ResetMask();  // #159
        vgather((__ubuf__ uint32_t*)(view_12.ptr()), coordinate_offsets.ptr(), (uint32_t)((uint64_t)(packed.ptr()) + (uint64_t)(0)), (uint16_t)8, (uint8_t)(6));  // #159
        const Tensor<float, Position::UB> view_13 = coordinates[384];  // #160
        PipeBarrier<PIPE_V>();  // c220: V-V hazard #161
        ResetMask();  // #161
        vgather((__ubuf__ uint32_t*)(view_13.ptr()), coordinate_offsets.ptr(), (uint32_t)((uint64_t)(packed.ptr()) + (uint64_t)(4)), (uint16_t)8, (uint8_t)(6));  // #161
        const Tensor<float, Position::UB> view_14 = coordinates[768];  // #162
        PipeBarrier<PIPE_V>();  // c220: V-V hazard #163
        ResetMask();  // #163
        vgather((__ubuf__ uint32_t*)(view_14.ptr()), coordinate_offsets.ptr(), (uint32_t)((uint64_t)(packed.ptr()) + (uint64_t)(8)), (uint16_t)8, (uint8_t)(6));  // #163
        PipeBarrier<PIPE_V>();  // #164
        const Tensor<float, Position::UB> view_15 = object_coefficients;  // #165
        ResetMask();  // #166
        vgather((__ubuf__ uint32_t*)(view_15.ptr()), pose_offsets.ptr(), (uint32_t)((uint64_t)(pose_cache.ptr()) + (uint64_t)(0)), (uint16_t)8, (uint8_t)(6));  // #166
        const Tensor<float, Position::UB> view_16 = object_coefficients[384];  // #167
        PipeBarrier<PIPE_V>();  // c220: V-V hazard #168
        ResetMask();  // #168
        vgather((__ubuf__ uint32_t*)(view_16.ptr()), pose_offsets.ptr(), (uint32_t)((uint64_t)(pose_cache.ptr()) + (uint64_t)(4)), (uint16_t)8, (uint8_t)(6));  // #168
        const Tensor<float, Position::UB> view_17 = object_coefficients[768];  // #169
        PipeBarrier<PIPE_V>();  // c220: V-V hazard #170
        ResetMask();  // #170
        vgather((__ubuf__ uint32_t*)(view_17.ptr()), pose_offsets.ptr(), (uint32_t)((uint64_t)(pose_cache.ptr()) + (uint64_t)(8)), (uint16_t)8, (uint8_t)(6));  // #170
        const Tensor<float, Position::UB> view_18 = object_coefficients[1152];  // #171
        PipeBarrier<PIPE_V>();  // c220: V-V hazard #172
        ResetMask();  // #172
        vgather((__ubuf__ uint32_t*)(view_18.ptr()), pose_offsets.ptr(), (uint32_t)((uint64_t)(pose_cache.ptr()) + (uint64_t)(12)), (uint16_t)8, (uint8_t)(6));  // #172
        PipeBarrier<PIPE_V>();  // #173
        const Tensor<float, Position::UB> view_19 = packed;  // #174
        const Tensor<float, Position::UB> view_20 = work;  // #175
        const Tensor<float, Position::UB> view_21 = work[1152];  // #176
        const Tensor<float, Position::UB> view_22 = object_coefficients;  // #177
        const Tensor<float, Position::UB> view_23 = work[4224];  // #178
        const Tensor<float, Position::UB> view_24 = work[5376];  // #179
        const Tensor<float, Position::UB> view_25 = work[6528];  // #180
        const Tensor<float, Position::UB> view_26 = work[7680];  // #181
        const Tensor<float, Position::UB> view_27 = work[8832];  // #182
        const Tensor<float, Position::UB> view_28 = work[9984];  // #183
        const Tensor<float, Position::UB> view_29 = work[11136];  // #184
        const Tensor<float, Position::UB> view_30 = work[12288];  // #185
        SetMaskCount();  // #186
        SetVectorMask(1152);  // #186
        vmul(view_20.ptr(), coordinates.ptr(), view_22.ptr(), (uint8_t)(18), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)8, (uint8_t)8, (uint8_t)8);  // #186
        SetMaskNorm();  // #186
        ResetMask();  // #186
        PipeBarrier<PIPE_V>();  // c220: V-V hazard #187
        SetMaskCount();  // #187
        SetVectorMask(1152);  // #187
        vmuls(view_23.ptr(), coordinates.ptr(), (float)(4097.0f), (uint8_t)(18), (uint16_t)1, (uint16_t)1, (uint16_t)8, (uint16_t)8);  // #187
        SetMaskNorm();  // #187
        ResetMask();  // #187
        PipeBarrier<PIPE_V>();  // c220: V-V hazard #188
        SetMaskCount();  // #188
        SetVectorMask(1152);  // #188
        vmuls(view_25.ptr(), view_22.ptr(), (float)(4097.0f), (uint8_t)(18), (uint16_t)1, (uint16_t)1, (uint16_t)8, (uint16_t)8);  // #188
        SetMaskNorm();  // #188
        ResetMask();  // #188
        PipeBarrier<PIPE_V>();  // #189
        SetMaskCount();  // #190
        SetVectorMask(1152);  // #190
        vsub(view_24.ptr(), view_23.ptr(), coordinates.ptr(), (uint8_t)(18), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)8, (uint8_t)8, (uint8_t)8);  // #190
        SetMaskNorm();  // #190
        ResetMask();  // #190
        PipeBarrier<PIPE_V>();  // c220: V-V hazard #191
        SetMaskCount();  // #191
        SetVectorMask(1152);  // #191
        vsub(view_26.ptr(), view_25.ptr(), view_22.ptr(), (uint8_t)(18), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)8, (uint8_t)8, (uint8_t)8);  // #191
        SetMaskNorm();  // #191
        ResetMask();  // #191
        PipeBarrier<PIPE_V>();  // #192
        SetMaskCount();  // #193
        SetVectorMask(1152);  // #193
        vsub(view_23.ptr(), view_23.ptr(), view_24.ptr(), (uint8_t)(18), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)8, (uint8_t)8, (uint8_t)8);  // #193
        SetMaskNorm();  // #193
        ResetMask();  // #193
        PipeBarrier<PIPE_V>();  // c220: V-V hazard #194
        SetMaskCount();  // #194
        SetVectorMask(1152);  // #194
        vsub(view_25.ptr(), view_25.ptr(), view_26.ptr(), (uint8_t)(18), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)8, (uint8_t)8, (uint8_t)8);  // #194
        SetMaskNorm();  // #194
        ResetMask();  // #194
        PipeBarrier<PIPE_V>();  // #195
        SetMaskCount();  // #196
        SetVectorMask(1152);  // #196
        vsub(view_24.ptr(), coordinates.ptr(), view_23.ptr(), (uint8_t)(18), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)8, (uint8_t)8, (uint8_t)8);  // #196
        SetMaskNorm();  // #196
        ResetMask();  // #196
        PipeBarrier<PIPE_V>();  // c220: V-V hazard #197
        SetMaskCount();  // #197
        SetVectorMask(1152);  // #197
        vsub(view_26.ptr(), view_22.ptr(), view_25.ptr(), (uint8_t)(18), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)8, (uint8_t)8, (uint8_t)8);  // #197
        SetMaskNorm();  // #197
        ResetMask();  // #197
        PipeBarrier<PIPE_V>();  // #198
        SetMaskCount();  // #199
        SetVectorMask(1152);  // #199
        vmul(view_27.ptr(), view_23.ptr(), view_25.ptr(), (uint8_t)(18), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)8, (uint8_t)8, (uint8_t)8);  // #199
        SetMaskNorm();  // #199
        ResetMask();  // #199
        PipeBarrier<PIPE_V>();  // c220: V-V hazard #200
        SetMaskCount();  // #200
        SetVectorMask(1152);  // #200
        vmul(view_28.ptr(), view_24.ptr(), view_25.ptr(), (uint8_t)(18), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)8, (uint8_t)8, (uint8_t)8);  // #200
        SetMaskNorm();  // #200
        ResetMask();  // #200
        PipeBarrier<PIPE_V>();  // c220: V-V hazard #201
        SetMaskCount();  // #201
        SetVectorMask(1152);  // #201
        vmul(view_29.ptr(), view_23.ptr(), view_26.ptr(), (uint8_t)(18), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)8, (uint8_t)8, (uint8_t)8);  // #201
        SetMaskNorm();  // #201
        ResetMask();  // #201
        PipeBarrier<PIPE_V>();  // c220: V-V hazard #202
        SetMaskCount();  // #202
        SetVectorMask(1152);  // #202
        vmul(view_30.ptr(), view_24.ptr(), view_26.ptr(), (uint8_t)(18), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)8, (uint8_t)8, (uint8_t)8);  // #202
        SetMaskNorm();  // #202
        ResetMask();  // #202
        PipeBarrier<PIPE_V>();  // #203
        SetMaskCount();  // #204
        SetVectorMask(1152);  // #204
        vsub(view_21.ptr(), view_20.ptr(), view_27.ptr(), (uint8_t)(18), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)8, (uint8_t)8, (uint8_t)8);  // #204
        SetMaskNorm();  // #204
        ResetMask();  // #204
        PipeBarrier<PIPE_V>();  // #205
        SetMaskCount();  // #206
        SetVectorMask(1152);  // #206
        vsub(view_21.ptr(), view_21.ptr(), view_28.ptr(), (uint8_t)(18), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)8, (uint8_t)8, (uint8_t)8);  // #206
        SetMaskNorm();  // #206
        ResetMask();  // #206
        PipeBarrier<PIPE_V>();  // #207
        SetMaskCount();  // #208
        SetVectorMask(1152);  // #208
        vsub(view_21.ptr(), view_21.ptr(), view_29.ptr(), (uint8_t)(18), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)8, (uint8_t)8, (uint8_t)8);  // #208
        SetMaskNorm();  // #208
        ResetMask();  // #208
        PipeBarrier<PIPE_V>();  // #209
        SetMaskCount();  // #210
        SetVectorMask(1152);  // #210
        vsub(view_21.ptr(), view_30.ptr(), view_21.ptr(), (uint8_t)(18), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)8, (uint8_t)8, (uint8_t)8);  // #210
        SetMaskNorm();  // #210
        ResetMask();  // #210
        PipeBarrier<PIPE_V>();  // #211
        const Tensor<float, Position::UB> view_31 = work[3456];  // #212
        const Tensor<float, Position::UB> view_32 = work[3840];  // #213
        const Tensor<float, Position::UB> view_33 = work[2304];  // #214
        const Tensor<float, Position::UB> view_34 = work[2688];  // #215
        const Tensor<float, Position::UB> view_35 = work;  // #216
        const Tensor<float, Position::UB> view_36 = work[384];  // #217
        SetMaskCount();  // #218
        SetVectorMask(384);  // #218
        vadd(view_33.ptr(), view_35.ptr(), view_36.ptr(), (uint8_t)(6), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)8, (uint8_t)8, (uint8_t)8);  // #218
        SetMaskNorm();  // #218
        ResetMask();  // #218
        PipeBarrier<PIPE_V>();  // #219
        SetMaskCount();  // #220
        SetVectorMask(384);  // #220
        vsub(view_32.ptr(), view_33.ptr(), view_35.ptr(), (uint8_t)(6), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)8, (uint8_t)8, (uint8_t)8);  // #220
        SetMaskNorm();  // #220
        ResetMask();  // #220
        PipeBarrier<PIPE_V>();  // #221
        SetMaskCount();  // #222
        SetVectorMask(384);  // #222
        vsub(view_31.ptr(), view_33.ptr(), view_32.ptr(), (uint8_t)(6), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)8, (uint8_t)8, (uint8_t)8);  // #222
        SetMaskNorm();  // #222
        ResetMask();  // #222
        PipeBarrier<PIPE_V>();  // c220: V-V hazard #223
        SetMaskCount();  // #223
        SetVectorMask(384);  // #223
        vsub(view_32.ptr(), view_36.ptr(), view_32.ptr(), (uint8_t)(6), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)8, (uint8_t)8, (uint8_t)8);  // #223
        SetMaskNorm();  // #223
        ResetMask();  // #223
        PipeBarrier<PIPE_V>();  // #224
        SetMaskCount();  // #225
        SetVectorMask(384);  // #225
        vsub(view_31.ptr(), view_35.ptr(), view_31.ptr(), (uint8_t)(6), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)8, (uint8_t)8, (uint8_t)8);  // #225
        SetMaskNorm();  // #225
        ResetMask();  // #225
        PipeBarrier<PIPE_V>();  // #226
        SetMaskCount();  // #227
        SetVectorMask(384);  // #227
        vadd(view_34.ptr(), view_31.ptr(), view_32.ptr(), (uint8_t)(6), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)8, (uint8_t)8, (uint8_t)8);  // #227
        SetMaskNorm();  // #227
        ResetMask();  // #227
        PipeBarrier<PIPE_V>();  // #228
        const Tensor<float, Position::UB> view_37 = work[3072];  // #229
        const Tensor<float, Position::UB> view_38 = work[2304];  // #230
        const Tensor<float, Position::UB> view_39 = work[768];  // #231
        SetMaskCount();  // #232
        SetVectorMask(384);  // #232
        vadd(view_19.ptr(), view_38.ptr(), view_39.ptr(), (uint8_t)(6), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)8, (uint8_t)8, (uint8_t)8);  // #232
        SetMaskNorm();  // #232
        ResetMask();  // #232
        PipeBarrier<PIPE_V>();  // #233
        SetMaskCount();  // #234
        SetVectorMask(384);  // #234
        vsub(view_32.ptr(), view_19.ptr(), view_38.ptr(), (uint8_t)(6), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)8, (uint8_t)8, (uint8_t)8);  // #234
        SetMaskNorm();  // #234
        ResetMask();  // #234
        PipeBarrier<PIPE_V>();  // #235
        SetMaskCount();  // #236
        SetVectorMask(384);  // #236
        vsub(view_31.ptr(), view_19.ptr(), view_32.ptr(), (uint8_t)(6), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)8, (uint8_t)8, (uint8_t)8);  // #236
        SetMaskNorm();  // #236
        ResetMask();  // #236
        PipeBarrier<PIPE_V>();  // c220: V-V hazard #237
        SetMaskCount();  // #237
        SetVectorMask(384);  // #237
        vsub(view_32.ptr(), view_39.ptr(), view_32.ptr(), (uint8_t)(6), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)8, (uint8_t)8, (uint8_t)8);  // #237
        SetMaskNorm();  // #237
        ResetMask();  // #237
        PipeBarrier<PIPE_V>();  // #238
        SetMaskCount();  // #239
        SetVectorMask(384);  // #239
        vsub(view_31.ptr(), view_38.ptr(), view_31.ptr(), (uint8_t)(6), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)8, (uint8_t)8, (uint8_t)8);  // #239
        SetMaskNorm();  // #239
        ResetMask();  // #239
        PipeBarrier<PIPE_V>();  // #240
        SetMaskCount();  // #241
        SetVectorMask(384);  // #241
        vadd(view_37.ptr(), view_31.ptr(), view_32.ptr(), (uint8_t)(6), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)8, (uint8_t)8, (uint8_t)8);  // #241
        SetMaskNorm();  // #241
        ResetMask();  // #241
        PipeBarrier<PIPE_V>();  // #242
        const Tensor<float, Position::UB> correction = work[1152];  // #243
        const Tensor<float, Position::UB> view_40 = work[1536];  // #244
        SetMaskCount();  // #245
        SetVectorMask(384);  // #245
        vadd(correction.ptr(), correction.ptr(), view_40.ptr(), (uint8_t)(6), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)8, (uint8_t)8, (uint8_t)8);  // #245
        SetMaskNorm();  // #245
        ResetMask();  // #245
        const Tensor<float, Position::UB> view_41 = work[2688];  // #246
        const Tensor<float, Position::UB> view_42 = work[2688];  // #247
        const Tensor<float, Position::UB> view_43 = work[3072];  // #248
        PipeBarrier<PIPE_V>();  // c220: V-V hazard #249
        SetMaskCount();  // #249
        SetVectorMask(384);  // #249
        vadd(view_41.ptr(), view_42.ptr(), view_43.ptr(), (uint8_t)(6), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)8, (uint8_t)8, (uint8_t)8);  // #249
        SetMaskNorm();  // #249
        ResetMask();  // #249
        PipeBarrier<PIPE_V>();  // #250
        const Tensor<float, Position::UB> view_44 = work[1920];  // #251
        SetMaskCount();  // #252
        SetVectorMask(384);  // #252
        vadd(correction.ptr(), correction.ptr(), view_44.ptr(), (uint8_t)(6), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)8, (uint8_t)8, (uint8_t)8);  // #252
        SetMaskNorm();  // #252
        ResetMask();  // #252
        PipeBarrier<PIPE_V>();  // #253
        const Tensor<float, Position::UB> view_45 = work[2688];  // #254
        SetMaskCount();  // #255
        SetVectorMask(384);  // #255
        vadd(correction.ptr(), view_45.ptr(), correction.ptr(), (uint8_t)(6), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)8, (uint8_t)8, (uint8_t)8);  // #255
        SetMaskNorm();  // #255
        ResetMask();  // #255
        PipeBarrier<PIPE_V>();  // #256
        SetMaskCount();  // #257
        SetVectorMask(384);  // #257
        vadd(view_19.ptr(), view_19.ptr(), correction.ptr(), (uint8_t)(6), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)8, (uint8_t)8, (uint8_t)8);  // #257
        SetMaskNorm();  // #257
        ResetMask();  // #257
        PipeBarrier<PIPE_V>();  // #258
        const Tensor<float, Position::UB> view_46 = object_coefficients[1152];  // #259
        SetMaskCount();  // #260
        SetVectorMask(384);  // #260
        vadd(packed.ptr(), packed.ptr(), view_46.ptr(), (uint8_t)(6), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)8, (uint8_t)8, (uint8_t)8);  // #260
        SetMaskNorm();  // #260
        ResetMask();  // #260
        PipeBarrier<PIPE_V>();  // #261
        PipeBarrier<PIPE_ALL>();  // #262
        const GMTensor<float> view_47 = world_vertices[mul_10];  // #265 #263 #264
        ub_to_gm_pad(view_47, packed, 1, mul_11 * 4, 0, 0);  // #401 #266
        PipeBarrier<PIPE_ALL>();  // #267
        const Tensor<float, Position::UB> view_48 = coordinates;  // #268
        ResetMask();  // #269
        vgather((__ubuf__ uint32_t*)(view_48.ptr()), coordinate_offsets.ptr(), (uint32_t)((uint64_t)(packed.ptr()) + (uint64_t)(0)), (uint16_t)8, (uint8_t)(6));  // #269
        const Tensor<float, Position::UB> view_49 = coordinates[384];  // #270
        PipeBarrier<PIPE_V>();  // c220: V-V hazard #271
        ResetMask();  // #271
        vgather((__ubuf__ uint32_t*)(view_49.ptr()), coordinate_offsets.ptr(), (uint32_t)((uint64_t)(packed.ptr()) + (uint64_t)(4)), (uint16_t)8, (uint8_t)(6));  // #271
        const Tensor<float, Position::UB> view_50 = coordinates[768];  // #272
        PipeBarrier<PIPE_V>();  // c220: V-V hazard #273
        ResetMask();  // #273
        vgather((__ubuf__ uint32_t*)(view_50.ptr()), coordinate_offsets.ptr(), (uint32_t)((uint64_t)(packed.ptr()) + (uint64_t)(8)), (uint16_t)8, (uint8_t)(6));  // #273
        PipeBarrier<PIPE_V>();  // #274
        for (int32_t view_51 = 0; view_51 < views; view_51 += 1) {  // #397
            const Tensor<float, Position::UB> coefficients = camera_coefficients[((4 * view_51) * 384)];  // #275 #279
            const Tensor<float, Position::UB> view_52 = packed;  // #280
            const Tensor<float, Position::UB> view_53 = work;  // #281
            const Tensor<float, Position::UB> view_54 = work[1152];  // #282
            const Tensor<float, Position::UB> view_55 = camera_coefficients[((4 * view_51) * 384)];  // #283
            const Tensor<float, Position::UB> view_56 = work[4224];  // #284
            const Tensor<float, Position::UB> view_57 = work[5376];  // #285
            const Tensor<float, Position::UB> view_58 = work[6528];  // #286
            const Tensor<float, Position::UB> view_59 = work[7680];  // #287
            const Tensor<float, Position::UB> view_60 = work[8832];  // #288
            const Tensor<float, Position::UB> view_61 = work[9984];  // #289
            const Tensor<float, Position::UB> view_62 = work[11136];  // #290
            const Tensor<float, Position::UB> view_63 = work[12288];  // #291
            PipeBarrier<PIPE_V>();  // c220: V-V hazard #292
            SetMaskCount();  // #292
            SetVectorMask(1152);  // #292
            vmul(view_53.ptr(), coordinates.ptr(), view_55.ptr(), (uint8_t)(18), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)8, (uint8_t)8, (uint8_t)8);  // #292
            SetMaskNorm();  // #292
            ResetMask();  // #292
            PipeBarrier<PIPE_V>();  // c220: V-V hazard #293
            SetMaskCount();  // #293
            SetVectorMask(1152);  // #293
            vmuls(view_56.ptr(), coordinates.ptr(), (float)(4097.0f), (uint8_t)(18), (uint16_t)1, (uint16_t)1, (uint16_t)8, (uint16_t)8);  // #293
            SetMaskNorm();  // #293
            ResetMask();  // #293
            PipeBarrier<PIPE_V>();  // c220: V-V hazard #294
            SetMaskCount();  // #294
            SetVectorMask(1152);  // #294
            vmuls(view_58.ptr(), view_55.ptr(), (float)(4097.0f), (uint8_t)(18), (uint16_t)1, (uint16_t)1, (uint16_t)8, (uint16_t)8);  // #294
            SetMaskNorm();  // #294
            ResetMask();  // #294
            PipeBarrier<PIPE_V>();  // #295
            SetMaskCount();  // #296
            SetVectorMask(1152);  // #296
            vsub(view_57.ptr(), view_56.ptr(), coordinates.ptr(), (uint8_t)(18), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)8, (uint8_t)8, (uint8_t)8);  // #296
            SetMaskNorm();  // #296
            ResetMask();  // #296
            PipeBarrier<PIPE_V>();  // c220: V-V hazard #297
            SetMaskCount();  // #297
            SetVectorMask(1152);  // #297
            vsub(view_59.ptr(), view_58.ptr(), view_55.ptr(), (uint8_t)(18), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)8, (uint8_t)8, (uint8_t)8);  // #297
            SetMaskNorm();  // #297
            ResetMask();  // #297
            PipeBarrier<PIPE_V>();  // #298
            SetMaskCount();  // #299
            SetVectorMask(1152);  // #299
            vsub(view_56.ptr(), view_56.ptr(), view_57.ptr(), (uint8_t)(18), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)8, (uint8_t)8, (uint8_t)8);  // #299
            SetMaskNorm();  // #299
            ResetMask();  // #299
            PipeBarrier<PIPE_V>();  // c220: V-V hazard #300
            SetMaskCount();  // #300
            SetVectorMask(1152);  // #300
            vsub(view_58.ptr(), view_58.ptr(), view_59.ptr(), (uint8_t)(18), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)8, (uint8_t)8, (uint8_t)8);  // #300
            SetMaskNorm();  // #300
            ResetMask();  // #300
            PipeBarrier<PIPE_V>();  // #301
            SetMaskCount();  // #302
            SetVectorMask(1152);  // #302
            vsub(view_57.ptr(), coordinates.ptr(), view_56.ptr(), (uint8_t)(18), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)8, (uint8_t)8, (uint8_t)8);  // #302
            SetMaskNorm();  // #302
            ResetMask();  // #302
            PipeBarrier<PIPE_V>();  // c220: V-V hazard #303
            SetMaskCount();  // #303
            SetVectorMask(1152);  // #303
            vsub(view_59.ptr(), view_55.ptr(), view_58.ptr(), (uint8_t)(18), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)8, (uint8_t)8, (uint8_t)8);  // #303
            SetMaskNorm();  // #303
            ResetMask();  // #303
            PipeBarrier<PIPE_V>();  // #304
            SetMaskCount();  // #305
            SetVectorMask(1152);  // #305
            vmul(view_60.ptr(), view_56.ptr(), view_58.ptr(), (uint8_t)(18), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)8, (uint8_t)8, (uint8_t)8);  // #305
            SetMaskNorm();  // #305
            ResetMask();  // #305
            PipeBarrier<PIPE_V>();  // c220: V-V hazard #306
            SetMaskCount();  // #306
            SetVectorMask(1152);  // #306
            vmul(view_61.ptr(), view_57.ptr(), view_58.ptr(), (uint8_t)(18), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)8, (uint8_t)8, (uint8_t)8);  // #306
            SetMaskNorm();  // #306
            ResetMask();  // #306
            PipeBarrier<PIPE_V>();  // c220: V-V hazard #307
            SetMaskCount();  // #307
            SetVectorMask(1152);  // #307
            vmul(view_62.ptr(), view_56.ptr(), view_59.ptr(), (uint8_t)(18), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)8, (uint8_t)8, (uint8_t)8);  // #307
            SetMaskNorm();  // #307
            ResetMask();  // #307
            PipeBarrier<PIPE_V>();  // c220: V-V hazard #308
            SetMaskCount();  // #308
            SetVectorMask(1152);  // #308
            vmul(view_63.ptr(), view_57.ptr(), view_59.ptr(), (uint8_t)(18), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)8, (uint8_t)8, (uint8_t)8);  // #308
            SetMaskNorm();  // #308
            ResetMask();  // #308
            PipeBarrier<PIPE_V>();  // #309
            SetMaskCount();  // #310
            SetVectorMask(1152);  // #310
            vsub(view_54.ptr(), view_53.ptr(), view_60.ptr(), (uint8_t)(18), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)8, (uint8_t)8, (uint8_t)8);  // #310
            SetMaskNorm();  // #310
            ResetMask();  // #310
            PipeBarrier<PIPE_V>();  // #311
            SetMaskCount();  // #312
            SetVectorMask(1152);  // #312
            vsub(view_54.ptr(), view_54.ptr(), view_61.ptr(), (uint8_t)(18), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)8, (uint8_t)8, (uint8_t)8);  // #312
            SetMaskNorm();  // #312
            ResetMask();  // #312
            PipeBarrier<PIPE_V>();  // #313
            SetMaskCount();  // #314
            SetVectorMask(1152);  // #314
            vsub(view_54.ptr(), view_54.ptr(), view_62.ptr(), (uint8_t)(18), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)8, (uint8_t)8, (uint8_t)8);  // #314
            SetMaskNorm();  // #314
            ResetMask();  // #314
            PipeBarrier<PIPE_V>();  // #315
            SetMaskCount();  // #316
            SetVectorMask(1152);  // #316
            vsub(view_54.ptr(), view_63.ptr(), view_54.ptr(), (uint8_t)(18), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)8, (uint8_t)8, (uint8_t)8);  // #316
            SetMaskNorm();  // #316
            ResetMask();  // #316
            PipeBarrier<PIPE_V>();  // #317
            const Tensor<float, Position::UB> view_64 = work[3456];  // #318
            const Tensor<float, Position::UB> view_65 = work[3840];  // #319
            const Tensor<float, Position::UB> view_66 = work[2304];  // #320
            const Tensor<float, Position::UB> view_67 = work[2688];  // #321
            const Tensor<float, Position::UB> view_68 = work;  // #322
            const Tensor<float, Position::UB> view_69 = work[384];  // #323
            SetMaskCount();  // #324
            SetVectorMask(384);  // #324
            vadd(view_66.ptr(), view_68.ptr(), view_69.ptr(), (uint8_t)(6), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)8, (uint8_t)8, (uint8_t)8);  // #324
            SetMaskNorm();  // #324
            ResetMask();  // #324
            PipeBarrier<PIPE_V>();  // #325
            SetMaskCount();  // #326
            SetVectorMask(384);  // #326
            vsub(view_65.ptr(), view_66.ptr(), view_68.ptr(), (uint8_t)(6), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)8, (uint8_t)8, (uint8_t)8);  // #326
            SetMaskNorm();  // #326
            ResetMask();  // #326
            PipeBarrier<PIPE_V>();  // #327
            SetMaskCount();  // #328
            SetVectorMask(384);  // #328
            vsub(view_64.ptr(), view_66.ptr(), view_65.ptr(), (uint8_t)(6), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)8, (uint8_t)8, (uint8_t)8);  // #328
            SetMaskNorm();  // #328
            ResetMask();  // #328
            PipeBarrier<PIPE_V>();  // c220: V-V hazard #329
            SetMaskCount();  // #329
            SetVectorMask(384);  // #329
            vsub(view_65.ptr(), view_69.ptr(), view_65.ptr(), (uint8_t)(6), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)8, (uint8_t)8, (uint8_t)8);  // #329
            SetMaskNorm();  // #329
            ResetMask();  // #329
            PipeBarrier<PIPE_V>();  // #330
            SetMaskCount();  // #331
            SetVectorMask(384);  // #331
            vsub(view_64.ptr(), view_68.ptr(), view_64.ptr(), (uint8_t)(6), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)8, (uint8_t)8, (uint8_t)8);  // #331
            SetMaskNorm();  // #331
            ResetMask();  // #331
            PipeBarrier<PIPE_V>();  // #332
            SetMaskCount();  // #333
            SetVectorMask(384);  // #333
            vadd(view_67.ptr(), view_64.ptr(), view_65.ptr(), (uint8_t)(6), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)8, (uint8_t)8, (uint8_t)8);  // #333
            SetMaskNorm();  // #333
            ResetMask();  // #333
            PipeBarrier<PIPE_V>();  // #334
            const Tensor<float, Position::UB> view_70 = work[3072];  // #335
            const Tensor<float, Position::UB> view_71 = work[2304];  // #336
            const Tensor<float, Position::UB> view_72 = work[768];  // #337
            SetMaskCount();  // #338
            SetVectorMask(384);  // #338
            vadd(view_52.ptr(), view_71.ptr(), view_72.ptr(), (uint8_t)(6), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)8, (uint8_t)8, (uint8_t)8);  // #338
            SetMaskNorm();  // #338
            ResetMask();  // #338
            PipeBarrier<PIPE_V>();  // #339
            SetMaskCount();  // #340
            SetVectorMask(384);  // #340
            vsub(view_65.ptr(), view_52.ptr(), view_71.ptr(), (uint8_t)(6), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)8, (uint8_t)8, (uint8_t)8);  // #340
            SetMaskNorm();  // #340
            ResetMask();  // #340
            PipeBarrier<PIPE_V>();  // #341
            SetMaskCount();  // #342
            SetVectorMask(384);  // #342
            vsub(view_64.ptr(), view_52.ptr(), view_65.ptr(), (uint8_t)(6), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)8, (uint8_t)8, (uint8_t)8);  // #342
            SetMaskNorm();  // #342
            ResetMask();  // #342
            PipeBarrier<PIPE_V>();  // c220: V-V hazard #343
            SetMaskCount();  // #343
            SetVectorMask(384);  // #343
            vsub(view_65.ptr(), view_72.ptr(), view_65.ptr(), (uint8_t)(6), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)8, (uint8_t)8, (uint8_t)8);  // #343
            SetMaskNorm();  // #343
            ResetMask();  // #343
            PipeBarrier<PIPE_V>();  // #344
            SetMaskCount();  // #345
            SetVectorMask(384);  // #345
            vsub(view_64.ptr(), view_71.ptr(), view_64.ptr(), (uint8_t)(6), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)8, (uint8_t)8, (uint8_t)8);  // #345
            SetMaskNorm();  // #345
            ResetMask();  // #345
            PipeBarrier<PIPE_V>();  // #346
            SetMaskCount();  // #347
            SetVectorMask(384);  // #347
            vadd(view_70.ptr(), view_64.ptr(), view_65.ptr(), (uint8_t)(6), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)8, (uint8_t)8, (uint8_t)8);  // #347
            SetMaskNorm();  // #347
            ResetMask();  // #347
            PipeBarrier<PIPE_V>();  // #348
            const Tensor<float, Position::UB> correction_1 = work[1152];  // #349
            const Tensor<float, Position::UB> view_73 = work[1536];  // #350
            SetMaskCount();  // #351
            SetVectorMask(384);  // #351
            vadd(correction_1.ptr(), correction_1.ptr(), view_73.ptr(), (uint8_t)(6), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)8, (uint8_t)8, (uint8_t)8);  // #351
            SetMaskNorm();  // #351
            ResetMask();  // #351
            const Tensor<float, Position::UB> view_74 = work[2688];  // #352
            const Tensor<float, Position::UB> view_75 = work[2688];  // #353
            const Tensor<float, Position::UB> view_76 = work[3072];  // #354
            PipeBarrier<PIPE_V>();  // c220: V-V hazard #355
            SetMaskCount();  // #355
            SetVectorMask(384);  // #355
            vadd(view_74.ptr(), view_75.ptr(), view_76.ptr(), (uint8_t)(6), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)8, (uint8_t)8, (uint8_t)8);  // #355
            SetMaskNorm();  // #355
            ResetMask();  // #355
            PipeBarrier<PIPE_V>();  // #356
            const Tensor<float, Position::UB> view_77 = work[1920];  // #357
            SetMaskCount();  // #358
            SetVectorMask(384);  // #358
            vadd(correction_1.ptr(), correction_1.ptr(), view_77.ptr(), (uint8_t)(6), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)8, (uint8_t)8, (uint8_t)8);  // #358
            SetMaskNorm();  // #358
            ResetMask();  // #358
            PipeBarrier<PIPE_V>();  // #359
            const Tensor<float, Position::UB> view_78 = work[2688];  // #360
            SetMaskCount();  // #361
            SetVectorMask(384);  // #361
            vadd(correction_1.ptr(), view_78.ptr(), correction_1.ptr(), (uint8_t)(6), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)8, (uint8_t)8, (uint8_t)8);  // #361
            SetMaskNorm();  // #361
            ResetMask();  // #361
            PipeBarrier<PIPE_V>();  // #362
            SetMaskCount();  // #363
            SetVectorMask(384);  // #363
            vadd(view_52.ptr(), view_52.ptr(), correction_1.ptr(), (uint8_t)(6), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)8, (uint8_t)8, (uint8_t)8);  // #363
            SetMaskNorm();  // #363
            ResetMask();  // #363
            PipeBarrier<PIPE_V>();  // #364
            const Tensor<float, Position::UB> view_79 = camera_coefficients[(((4 * view_51) + 3) * 384)];  // #365
            SetMaskCount();  // #366
            SetVectorMask(384);  // #366
            vsub(packed.ptr(), packed.ptr(), view_79.ptr(), (uint8_t)(6), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)8, (uint8_t)8, (uint8_t)8);  // #366
            SetMaskNorm();  // #366
            ResetMask();  // #366
            PipeBarrier<PIPE_ALL>();  // #367
            const GMTensor<float> view_80 = camera_vertices[((view_51 * vertex_pitch) + mul_10)];  // #370 #368 #369
            ub_to_gm_pad(view_80, packed, 1, mul_11 * 4, 0, 0);  // #402 #371
            PipeBarrier<PIPE_ALL>();  // #372
        }
    }
    return;  // #377
}
