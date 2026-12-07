#pragma once
#include "tensorutils_cce.h"
using namespace ascrip;

__aicore__ inline void robocasa_batch_cull_chunks_vec(GM_ADDR owners_, GM_ADDR centers_, GM_ADDR radii_, GM_ADDR poses_, GM_ADDR world_from_camera_, GM_ADDR camera_, GM_ADDR scratch_, GM_ADDR counts_, int32_t chunk_count, int32_t pose_count, int32_t group_count, int32_t views, GM_ADDR workspace)
{
    GMTensor<int64_t> owners((__gm__ int64_t*)owners_);
    GMTensor<float> centers((__gm__ float*)centers_);
    GMTensor<float> radii((__gm__ float*)radii_);
    GMTensor<float> poses((__gm__ float*)poses_);
    GMTensor<float> world_from_camera((__gm__ float*)world_from_camera_);
    GMTensor<float> camera((__gm__ float*)camera_);
    GMTensor<int32_t> scratch((__gm__ int32_t*)scratch_);
    GMTensor<int32_t> counts((__gm__ int32_t*)counts_);
    SetAtomicNone();
    ResetMask();
    SetMaskNorm();
    const int32_t core = GetVecIdx();  // #1
    const int32_t view = ascrip::FloorMod<int32_t>(core, views);  // #2
    const int32_t idiv_1 = core / views;  // #325
    const int32_t idiv_2 = core % views;  // #326
    const int32_t vec_count = GetVecNum();  // #4
    const int32_t sub_1 = ((vec_count + views) - 1) - view;  // #5 #6 #7
    const int32_t idiv_9 = sub_1 / views;  // #333
    const int32_t idiv_10 = sub_1 % views;  // #334
    const bool idiv_11 = idiv_10 != 0;  // #335
    const bool idiv_12 = sub_1 < 0;  // #336
    const bool idiv_14 = idiv_12 != false;  // #338
    const bool idiv_15 = idiv_11 && idiv_14;  // #339
    const int32_t idiv_16 = (idiv_15) ? (1) : (0);  // #340
    const int32_t workers = idiv_9 - idiv_16;  // #8
    const GMTensor<int32_t> view_3 = scratch[(view * (group_count * 256))];  // #11
    const GMTensor<int32_t> view_4 = counts[(view * (group_count * 8))];  // #12
    const Tensor<int32_t, Position::UB> ids((uint64_t)(0));  // #13
    const Tensor<int32_t, Position::UB> count_row((uint64_t)(1024));  // #14
    const Tensor<float, Position::UB> plane_norms((uint64_t)(1056));  // #15
    const float fx = camera.load(view * 8);  // #17 #18
    const float fy = camera.load((view * 8) + 1);  // #20 #21 #22
    const float cx = camera.load((view * 8) + 2);  // #24 #25 #26
    const float cy = camera.load((view * 8) + 3);  // #28 #29 #30
    const float near = camera.load((view * 8) + 4);  // #32 #33 #34
    const float right = camera.load((view * 8) + 6) - cx;  // #36 #37 #38 #39
    const float bottom = camera.load((view * 8) + 7) - cy;  // #41 #42 #43 #44
    plane_norms.store(0, (float)((fx * fx) + (cx * cx)));  // #45 #46 #47 #58
    plane_norms.store(4, (float)(0.0f));  // #60 #61
    plane_norms.store(1, (float)((fx * fx) + (right * right)));  // #48 #49 #50 #63
    plane_norms.store(5, (float)(0.0f));  // #65 #66
    plane_norms.store(2, (float)((fy * fy) + (cy * cy)));  // #51 #52 #53 #68
    plane_norms.store(6, (float)(0.0f));  // #70 #71
    plane_norms.store(3, (float)((fy * fy) + (bottom * bottom)));  // #54 #55 #56 #73
    plane_norms.store(7, (float)(0.0f));  // #75 #76
    PipeBarrier<PIPE_ALL>();  // #77
    SetMaskCount();  // #78
    SetVectorMask(8);  // #78
    vsqrt(plane_norms.ptr(), plane_norms.ptr(), (uint8_t)(1), (uint16_t)0, (uint16_t)0, (uint8_t)0, (uint8_t)0);  // #78
    SetMaskNorm();  // #78
    ResetMask();  // #78
    PipeBarrier<PIPE_ALL>();  // #79
    const float left_norm = plane_norms.load(0);  // #81
    const float right_norm = plane_norms.load(1);  // #83
    const float top_norm = plane_norms.load(2);  // #85
    const float bottom_norm = plane_norms.load(3);  // #87
    const float r00 = world_from_camera.load(view * 16);  // #89 #90
    const float r01 = world_from_camera.load((view * 16) + 1);  // #92 #93 #94
    const float r02 = world_from_camera.load((view * 16) + 2);  // #96 #97 #98
    const float tx = world_from_camera.load((view * 16) + 3);  // #100 #101 #102
    const float r10 = world_from_camera.load((view * 16) + 4);  // #104 #105 #106
    const float r11 = world_from_camera.load((view * 16) + 5);  // #108 #109 #110
    const float r12 = world_from_camera.load((view * 16) + 6);  // #112 #113 #114
    const float ty = world_from_camera.load((view * 16) + 7);  // #116 #117 #118
    const float r20 = world_from_camera.load((view * 16) + 8);  // #120 #121 #122
    const float r21 = world_from_camera.load((view * 16) + 9);  // #124 #125 #126
    const float r22 = world_from_camera.load((view * 16) + 10);  // #128 #129 #130
    const float tz = world_from_camera.load((view * 16) + 11);  // #132 #133 #134
    SetMaskCount();  // #135
    SetVectorMask(8);  // #135
    vector_dup(count_row.ptr(), (int32_t)(0), (uint8_t)(1), (uint16_t)1, 1, (uint8_t)8, 0);  // #135
    SetMaskNorm();  // #135
    ResetMask();  // #135
    PipeBarrier<PIPE_ALL>();  // #136
    for (int32_t group = idiv_1; ((workers) > 0 ? group < group_count : group > group_count); group += workers) {  // #321
        const int32_t first = group * 256;  // #137
        const int32_t end = Min(first + 256, chunk_count);  // #138 #139
        int32_t count_3_state = 0;  // #307
        for (int32_t chunk = first; chunk < end; chunk += 1) {  // #318
            const int32_t count_carry = (int32_t)(count_3_state);  // #308
            const int64_t owner = owners.load(chunk);  // #142
            const bool visible = owner < 0LL;  // #143
            const bool cmp = owner >= 0LL;  // #144
            bool visible_2_state = false;  // #309
            if (cmp) {  // #276
                const float x0 = centers.load(chunk * 3);  // #146 #147
                const float y0_ = centers.load((chunk * 3) + 1);  // #149 #150 #151
                const float z0 = centers.load((chunk * 3) + 2);  // #153 #154 #155
                const float dx = ((((poses.load(owner * 16LL) * x0) + (poses.load((owner * 16LL) + 1LL) * y0_)) + (poses.load((owner * 16LL) + 2LL) * z0)) + poses.load((owner * 16LL) + 3LL)) - tx;  // #157 #158 #159 #161 #162 #163 #164 #165 #167 #168 #169 #170 #171 #173 #174 #175 #176 #177
                const float dy = ((((poses.load((owner * 16LL) + 4LL) * x0) + (poses.load((owner * 16LL) + 5LL) * y0_)) + (poses.load((owner * 16LL) + 6LL) * z0)) + poses.load((owner * 16LL) + 7LL)) - ty;  // #179 #180 #181 #182 #184 #185 #186 #187 #188 #190 #191 #192 #193 #194 #196 #197 #198 #199 #200
                const float dz = ((((poses.load((owner * 16LL) + 8LL) * x0) + (poses.load((owner * 16LL) + 9LL) * y0_)) + (poses.load((owner * 16LL) + 10LL) * z0)) + poses.load((owner * 16LL) + 11LL)) - tz;  // #202 #203 #204 #205 #207 #208 #209 #210 #211 #213 #214 #215 #216 #217 #219 #220 #221 #222 #223
                const float x = ((dx * r00) + (dy * r10)) + (dz * r20);  // #224 #225 #226 #227 #228
                const float y = ((dx * r01) + (dy * r11)) + (dz * r21);  // #229 #230 #231 #232 #233
                const float z = ((dx * r02) + (dy * r12)) + (dz * r22);  // #234 #235 #236 #237 #238
                const float radius = (radii.load(chunk) * 1.0001f) + 1e-06f;  // #240 #241 #242
                const bool outside = (((((z + radius) < near) || (((fx * x) + (cx * z)) < (-(radius) * left_norm))) || (((right * z) - (fx * x)) < (-(radius) * right_norm))) || (((fy * y) + (cy * z)) < (-(radius) * top_norm))) || (((bottom * z) - (fy * y)) < (-(radius) * bottom_norm));  // #243 #244 #245 #246 #247 #248 #249 #250 #251 #252 #253 #254 #255 #256 #257 #258 #259 #260 #261 #262 #263 #264 #265 #266 #267 #268 #269 #270 #271 #272
                visible_2_state = !(outside);  // #273 #310
            } else {
                visible_2_state = visible;  // #311
            }
            const bool visible_2 = (bool)(visible_2_state);  // #312
            int32_t count_2_state = 0;  // #313
            if (visible_2) {  // #282
                ids.store(count_carry, (int32_t)(chunk));  // #278
                count_2_state = count_carry + 1;  // #279 #314
            } else {
                count_2_state = count_carry;  // #315
            }
            count_3_state = (int32_t)(count_2_state);  // #316 #317
        }
        const int32_t count_3 = (int32_t)(count_3_state);  // #319
        const int32_t idiv_17 = count_3 / 8;  // #341
        const int32_t idiv_18 = count_3 % 8;  // #342
        const bool idiv_19 = idiv_18 != 0;  // #343
        const bool idiv_20 = count_3 < 0;  // #344
        const bool idiv_22 = idiv_20 == false;  // #346
        const bool idiv_23 = idiv_19 && idiv_22;  // #347
        const int32_t idiv_24 = (idiv_23) ? (1) : (0);  // #348
        const int32_t idiv_25 = idiv_17 + idiv_24;  // #349
        const int32_t aligned = idiv_25 * 8;  // #285
        for (int32_t lane = count_3; lane < aligned; lane += 1) {  // #320
            ids.store(lane, (int32_t)(-1));  // #288
        }
        count_row.store(0, (int32_t)(count_3));  // #292
        PipeBarrier<PIPE_ALL>();  // #293
        if (aligned > 0) {  // #294 #298
            const GMTensor<int32_t> view_5 = scratch[((view * (group_count * 256)) + (group * 256))];  // #295
            const Tensor<int32_t, Position::UB> view_6 = ids;  // #296
            ub_to_gm_pad(view_5, view_6, 1, aligned * 4, 0, 0);  // #322 #297
        }
        const GMTensor<int32_t> view_7 = counts[((view * (group_count * 8)) + (group * 8))];  // #301
        ub_to_gm_pad(view_7, count_row, 1, 32, 0, 0);  // #302
        PipeBarrier<PIPE_ALL>();  // #303
    }
    return;  // #306
}
