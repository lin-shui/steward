#pragma once
#include "tensorutils_cce.h"
using namespace ascrip;

__aicore__ inline void sapien_batch_shade_vec(GM_ADDR triangles_, GM_ADDR depth_, GM_ADDR vertices_, GM_ADDR faces_, GM_ADDR attributes_, GM_ADDR tex_ids_, GM_ADDR cameras_, GM_ADDR rays_, GM_ADDR light_, GM_ADDR mip_widths_, GM_ADDR mip_heights_, GM_ADDR mip_offsets_, GM_ADDR level_counts_, GM_ADDR atlas_, GM_ADDR rgb_, GM_ADDR shade_status_, GM_ADDR sample_status_, int32_t pixels, int32_t width, int32_t pixel_pitch, int32_t vertex_count, int32_t vertex_pitch, int32_t triangle_count, int32_t ray_count, int32_t blocks, int32_t mip_elements, int32_t slot_count, int32_t mip_stride, int64_t texture_elements, int32_t rgb_pitch, int32_t sapien_version, int32_t views, GM_ADDR workspace)
{
    GMTensor<int32_t> triangles((__gm__ int32_t*)triangles_);
    GMTensor<int64_t> depth((__gm__ int64_t*)depth_);
    GMTensor<float> vertices((__gm__ float*)vertices_);
    GMTensor<int64_t> faces((__gm__ int64_t*)faces_);
    GMTensor<float> attributes((__gm__ float*)attributes_);
    GMTensor<int32_t> tex_ids((__gm__ int32_t*)tex_ids_);
    GMTensor<float> cameras((__gm__ float*)cameras_);
    GMTensor<float> rays((__gm__ float*)rays_);
    GMTensor<float> light((__gm__ float*)light_);
    GMTensor<int64_t> mip_widths((__gm__ int64_t*)mip_widths_);
    GMTensor<int64_t> mip_heights((__gm__ int64_t*)mip_heights_);
    GMTensor<int64_t> mip_offsets((__gm__ int64_t*)mip_offsets_);
    GMTensor<int64_t> level_counts((__gm__ int64_t*)level_counts_);
    GMTensor<float> atlas((__gm__ float*)atlas_);
    GMTensor<uint8_t> rgb((__gm__ uint8_t*)rgb_);
    GMTensor<int32_t> shade_status((__gm__ int32_t*)shade_status_);
    GMTensor<int32_t> sample_status((__gm__ int32_t*)sample_status_);
    SetAtomicNone();
    ResetMask();
    SetMaskNorm();
    const int32_t core = GetVecIdx();  // #1
    const int32_t view = ascrip::FloorMod<int32_t>(core, views);  // #2
    const int32_t idiv_1 = core / views;  // #4610
    const int32_t idiv_2 = core % views;  // #4611
    const int32_t vec_count = GetVecNum();  // #4
    const int32_t sub_1 = ((vec_count + views) - 1) - view;  // #5 #6 #7
    const int32_t idiv_9 = sub_1 / views;  // #4618
    const int32_t idiv_10 = sub_1 % views;  // #4619
    const bool idiv_11 = idiv_10 != 0;  // #4620
    const bool idiv_12 = sub_1 < 0;  // #4621
    const bool idiv_14 = idiv_12 != false;  // #4623
    const bool idiv_15 = idiv_11 && idiv_14;  // #4624
    const int32_t idiv_16 = (idiv_15) ? (1) : (0);  // #4625
    const int32_t workers = idiv_9 - idiv_16;  // #8
    const float load = cameras.load(view * 8);  // #13 #14
    const float load_1 = cameras.load((view * 8) + 1);  // #16 #17 #18
    const float load_2 = light.load(4);  // #20
    const float load_3 = light.load(5);  // #22
    const float load_4 = light.load(6);  // #24
    const int64_t texels = texture_elements / 3LL;  // #25
    const bool cmp = sapien_version == 2;  // #26
    int32_t samples_state = 0;  // #3353
    if (cmp) {  // #29
        samples_state = 4;  // #3354
    } else {
        samples_state = 1;  // #3355
    }
    const int32_t samples = (int32_t)(samples_state);  // #3356
    const Tensor<float, Position::UB> rho((uint64_t)(0));  // #30
    const Tensor<float, Position::UB> coordinates((uint64_t)(512));  // #31
    const Tensor<float, Position::UB> colors((uint64_t)(2560));  // #32
    const Tensor<float, Position::UB> normals((uint64_t)(3584));  // #33
    const Tensor<float, Position::UB> unit((uint64_t)(4352));  // #34
    const Tensor<float, Position::UB> work((uint64_t)(5120));  // #35
    const Tensor<int32_t, Position::UB> ids((uint64_t)(5888));  // #36
    const Tensor<int64_t, Position::UB> raw_depth((uint64_t)(6144));  // #37
    const Tensor<float, Position::UB> distances = raw_depth.as<float>();  // #38
    const Tensor<uint8_t, Position::UB> packed((uint64_t)(6656));  // #39
    const Tensor<int32_t, Position::UB> flags((uint64_t)(6848));  // #40
    const Tensor<int32_t, Position::UB> sampling_flags((uint64_t)(6880));  // #41
    const Tensor<uint32_t, Position::UB> interleave((uint64_t)(6912));  // #42
    const Tensor<float, Position::UB> factors((uint64_t)(7680));  // #43
    const Tensor<int16_t, Position::UB> quantized((uint64_t)(8448));  // #44
    const Tensor<half, Position::UB> half_((uint64_t)(8832));  // #45
    const Tensor<float, Position::UB> rect_tile((uint64_t)(9216));  // #46
    const Tensor<float, Position::UB> rect_weights((uint64_t)(25600));  // #47
    const Tensor<float, Position::UB> rect_coords((uint64_t)(27648));  // #48
    const Tensor<uint32_t, Position::UB> rect_offsets((uint64_t)(29696));  // #49
    const Tensor<uint8_t, Position::UB> rect_mask((uint64_t)(29952));  // #50
    const Tensor<float, Position::UB> tap_values((uint64_t)(29984));  // #51
    const Tensor<float, Position::UB> tap_weights((uint64_t)(31008));  // #52
    for (int32_t lane = 0; lane < 64; lane += 1) {  // #3357
        const int32_t mul_2 = lane * 4;  // #54
        const int32_t mul_3 = lane * 3;  // #56
        interleave.store(mul_3, (uint32_t)((uint32_t)(mul_2)));  // #55 #59
        const int32_t mul_4 = mul_2 + 256;  // #61
        interleave.store(mul_3 + 1, (uint32_t)((uint32_t)(mul_4)));  // #64 #62 #66
        const int32_t mul_6 = mul_2 + 512;  // #68
        interleave.store(mul_3 + 2, (uint32_t)((uint32_t)(mul_6)));  // #71 #69 #73
    }
    SetMaskCount();  // #76
    SetVectorMask(8);  // #76
    vector_dup(flags.ptr(), (int32_t)(0), (uint8_t)(1), (uint16_t)1, 1, (uint8_t)8, 0);  // #76
    SetMaskNorm();  // #76
    ResetMask();  // #76
    SetMaskCount();  // #77
    SetVectorMask(8);  // #77
    vector_dup(sampling_flags.ptr(), (int32_t)(0), (uint8_t)(1), (uint16_t)1, 1, (uint8_t)8, 0);  // #77
    SetMaskNorm();  // #77
    ResetMask();  // #77
    PipeBarrier<PIPE_ALL>();  // #78
    for (int32_t group = idiv_1; ((workers) > 0 ? group < blocks : group > blocks); group += workers) {  // #4605
        const int32_t first = group * 64;  // #79
        const int32_t valid = Min(64, pixels - first);  // #80 #81
        PipeBarrier<PIPE_V>();  // c220: V-V hazard #82
        SetMaskCount();  // #82
        SetVectorMask(128);  // #82
        vector_dup(rho.ptr(), (float)(1.0f), (uint8_t)(2), (uint16_t)1, 1, (uint8_t)8, 0);  // #82
        SetMaskNorm();  // #82
        ResetMask();  // #82
        SetMaskCount();  // #83
        SetVectorMask(256);  // #83
        vector_dup(colors.ptr(), (float)(0.0f), (uint8_t)(4), (uint16_t)1, 1, (uint8_t)8, 0);  // #83
        SetMaskNorm();  // #83
        ResetMask();  // #83
        SetMaskCount();  // #84
        SetVectorMask(192);  // #84
        vector_dup(normals.ptr(), (float)(0.0f), (uint8_t)(3), (uint16_t)1, 1, (uint8_t)8, 0);  // #84
        SetMaskNorm();  // #84
        ResetMask();  // #84
        const GMTensor<int32_t> view_2 = triangles[((view * pixel_pitch) + first)];  // #87
        gm_to_ub_pad(ids, view_2, 1, valid * 4, 0, 0);  // #4606 #88
        const GMTensor<int64_t> view_3 = depth[((view * pixel_pitch) + first)];  // #91
        gm_to_ub_pad(raw_depth, view_3, 1, valid * 8, 0, 0);  // #4607 #92
        PipeBarrier<PIPE_ALL>();  // #93
        const bool cmp_1 = valid == 64;  // #95
        bool solid_3_state = false;  // #3358
        int32_t uniform_3_state = 0;  // #3359
        if (cmp_1) {  // #248
            const int32_t first_id = ids.load(0);  // #97
            const bool cmp_2 = first_id >= 0;  // #98
            bool choice_state = false;  // #3360
            if (cmp_2) {  // #102
                choice_state = first_id < triangle_count;  // #99 #3361
            } else {
                choice_state = false;  // #3362
            }
            const bool choice = (bool)(choice_state);  // #3363
            bool solid_2_state = false;  // #3364
            int32_t uniform_2_state = 0;  // #3365
            if (choice) {  // #245
                vcmpvs_eq((__ubuf__ uint8_t*)(rect_mask.ptr()), ids.ptr(), (int32_t)(first_id), (uint8_t)(1), (uint16_t)0, (uint16_t)1, (uint16_t)0, (uint16_t)0);  // #103
                PipeBarrier<PIPE_ALL>();  // #104
                const Tensor<uint64_t, Position::UB> view_4 = rect_mask.as<uint64_t>();  // #105
                const Tensor<uint64_t, Position::UB> point_9 = rect_mask.as<uint64_t>();  // #106
                const bool cmp_4 = point_9.load(0) == ~(0);  // #107 #109 #110
                bool solid_1_state = false;  // #3366
                int32_t uniform_1_state = 0;  // #3367
                if (cmp_4) {  // #242
                    const int32_t diffuse = tex_ids.load(first_id * 2);  // #112 #113
                    const int32_t emissive = tex_ids.load((first_id * 2) + 1);  // #115 #116 #117
                    const bool cmp_5 = diffuse < 0;  // #118
                    bool solid_state = false;  // #3368
                    if (cmp_5) {  // #122
                        solid_state = emissive < 0;  // #119 #3369
                    } else {
                        solid_state = cmp_5;  // #3370
                    }
                    const bool solid = (bool)(solid_state);  // #3371
                    if (solid) {  // #239
                        const int64_t load_6 = faces.load(first_id * 3);  // #124 #125
                        const float load_7 = vertices.load((view * vertex_pitch) + (load_6 * 3LL));  // #127 #128 #129 #130
                        const float load_8 = vertices.load((view * vertex_pitch) + ((load_6 * 3LL) + 1LL));  // #132 #133 #134 #135 #136
                        const float load_9 = vertices.load((view * vertex_pitch) + ((load_6 * 3LL) + 2LL));  // #138 #139 #140 #141 #142
                        const int64_t load_10 = faces.load((first_id * 3) + 1);  // #144 #145 #146
                        const float sub_5 = vertices.load((view * vertex_pitch) + (load_10 * 3LL)) - load_7;  // #148 #149 #150 #151 #164
                        const float sub_6 = vertices.load((view * vertex_pitch) + ((load_10 * 3LL) + 1LL)) - load_8;  // #153 #154 #155 #156 #157 #165
                        const float sub_7 = vertices.load((view * vertex_pitch) + ((load_10 * 3LL) + 2LL)) - load_9;  // #159 #160 #161 #162 #163 #166
                        const int64_t load_14 = faces.load((first_id * 3) + 2);  // #168 #169 #170
                        const float sub_8 = vertices.load((view * vertex_pitch) + (load_14 * 3LL)) - load_7;  // #172 #173 #174 #175 #188
                        const float sub_9 = vertices.load((view * vertex_pitch) + ((load_14 * 3LL) + 1LL)) - load_8;  // #177 #178 #179 #180 #181 #189
                        const float sub_10 = vertices.load((view * vertex_pitch) + ((load_14 * 3LL) + 2LL)) - load_9;  // #183 #184 #185 #186 #187 #190
                        const float color = attributes.load(first_id * 13);  // #201 #202
                        const float emission = attributes.load((first_id * 13) + 3);  // #204 #205 #206
                        const Tensor<float, Position::UB> view_5 = colors;  // #207
                        SetMaskCount();  // #208 #209
                        SetVectorMask(64);  // #209
                        vector_dup(view_5.ptr(), (float)(color + emission), (uint8_t)(1), (uint16_t)1, 1, (uint8_t)8, 0);  // #209
                        SetMaskNorm();  // #209
                        ResetMask();  // #209
                        const Tensor<float, Position::UB> view_6 = normals;  // #210
                        SetMaskCount();  // #191 #192 #193 #211
                        SetVectorMask(64);  // #211
                        vector_dup(view_6.ptr(), (float)((sub_6 * sub_10) - (sub_7 * sub_9)), (uint8_t)(1), (uint16_t)1, 1, (uint8_t)8, 0);  // #211
                        SetMaskNorm();  // #211
                        ResetMask();  // #211
                        const float color_1 = attributes.load((first_id * 13) + 1);  // #213 #214 #215
                        const float emission_1 = attributes.load((first_id * 13) + 4);  // #217 #218 #219
                        const Tensor<float, Position::UB> view_7 = colors[64];  // #220
                        PipeBarrier<PIPE_V>();  // c220: V-V hazard #221 #222
                        SetMaskCount();  // #222
                        SetVectorMask(64);  // #222
                        vector_dup(view_7.ptr(), (float)(color_1 + emission_1), (uint8_t)(1), (uint16_t)1, 1, (uint8_t)8, 0);  // #222
                        SetMaskNorm();  // #222
                        ResetMask();  // #222
                        const Tensor<float, Position::UB> view_8 = normals[64];  // #223
                        SetMaskCount();  // #194 #195 #196 #224
                        SetVectorMask(64);  // #224
                        vector_dup(view_8.ptr(), (float)((sub_7 * sub_8) - (sub_5 * sub_10)), (uint8_t)(1), (uint16_t)1, 1, (uint8_t)8, 0);  // #224
                        SetMaskNorm();  // #224
                        ResetMask();  // #224
                        const float color_2 = attributes.load((first_id * 13) + 2);  // #226 #227 #228
                        const float emission_2 = attributes.load((first_id * 13) + 5);  // #230 #231 #232
                        const Tensor<float, Position::UB> view_9 = colors[128];  // #233
                        PipeBarrier<PIPE_V>();  // c220: V-V hazard #234 #235
                        SetMaskCount();  // #235
                        SetVectorMask(64);  // #235
                        vector_dup(view_9.ptr(), (float)(color_2 + emission_2), (uint8_t)(1), (uint16_t)1, 1, (uint8_t)8, 0);  // #235
                        SetMaskNorm();  // #235
                        ResetMask();  // #235
                        const Tensor<float, Position::UB> view_10 = normals[128];  // #236
                        SetMaskCount();  // #197 #198 #199 #237
                        SetVectorMask(64);  // #237
                        vector_dup(view_10.ptr(), (float)((sub_5 * sub_9) - (sub_6 * sub_8)), (uint8_t)(1), (uint16_t)1, 1, (uint8_t)8, 0);  // #237
                        SetMaskNorm();  // #237
                        ResetMask();  // #237
                        PipeBarrier<PIPE_ALL>();  // #238
                    }
                    solid_1_state = solid;  // #3372
                    uniform_1_state = first_id;  // #3373
                } else {
                    solid_1_state = false;  // #3374
                    uniform_1_state = -1;  // #3375
                }
                const bool solid_1 = (bool)(solid_1_state);  // #3376
                const int32_t uniform_1 = (int32_t)(uniform_1_state);  // #3377
                solid_2_state = solid_1;  // #3378
                uniform_2_state = uniform_1;  // #3379
            } else {
                solid_2_state = false;  // #3380
                uniform_2_state = -1;  // #3381
            }
            const bool solid_2 = (bool)(solid_2_state);  // #3382
            const int32_t uniform_2 = (int32_t)(uniform_2_state);  // #3383
            solid_3_state = solid_2;  // #3384
            uniform_3_state = uniform_2;  // #3385
        } else {
            solid_3_state = false;  // #3386
            uniform_3_state = -1;  // #3387
        }
        const bool solid_3 = (bool)(solid_3_state);  // #3388
        const int32_t uniform_3 = (int32_t)(uniform_3_state);  // #3389
        const bool not_1 = !(solid_3);  // #250
        int32_t invalid_face_4_state = 0;  // #3390
        if (not_1) {  // #815
            int32_t invalid_face_3_state = 0;  // #3391
            for (int32_t lane_1 = 0; lane_1 < valid; lane_1 += 1) {  // #3475
                const int32_t invalid_face_carry = (int32_t)(invalid_face_3_state);  // #3392
                const int32_t pixel = first + lane_1;  // #251
                const int32_t tid = ids.load(lane_1);  // #253
                const bool cmp_7 = tid != 2147483647;  // #254
                int32_t invalid_face_2_state = 0;  // #3393
                if (cmp_7) {  // #810
                    const bool cmp_8 = tid >= 0;  // #255
                    bool choice_1_state = false;  // #3394
                    if (cmp_8) {  // #259
                        choice_1_state = tid < triangle_count;  // #256 #3395
                    } else {
                        choice_1_state = false;  // #3396
                    }
                    const bool choice_1 = (bool)(choice_1_state);  // #3397
                    int32_t invalid_face_1_state = 0;  // #3398
                    if (choice_1) {  // #807
                        const int32_t mul_43 = 2 * lane_1;  // #260
                        const Tensor<float, Position::UB> point_31 = raw_depth.as<float>()[mul_43];  // #261
                        const float z = point_31.load(0);  // #262
                        const int64_t load_18 = faces.load(tid * 3);  // #264 #265
                        const float load_19 = vertices.load((view * vertex_pitch) + (load_18 * 3LL));  // #267 #268 #269 #270
                        const float load_20 = vertices.load((view * vertex_pitch) + ((load_18 * 3LL) + 1LL));  // #272 #273 #274 #275 #276
                        const float load_21 = vertices.load((view * vertex_pitch) + ((load_18 * 3LL) + 2LL));  // #278 #279 #280 #281 #282
                        const int64_t load_22 = faces.load((tid * 3) + 1);  // #284 #285 #286
                        const float sub_14 = vertices.load((view * vertex_pitch) + (load_22 * 3LL)) - load_19;  // #288 #289 #290 #291 #304
                        const float sub_15 = vertices.load((view * vertex_pitch) + ((load_22 * 3LL) + 1LL)) - load_20;  // #293 #294 #295 #296 #297 #305
                        const float sub_16 = vertices.load((view * vertex_pitch) + ((load_22 * 3LL) + 2LL)) - load_21;  // #299 #300 #301 #302 #303 #306
                        const int64_t load_26 = faces.load((tid * 3) + 2);  // #308 #309 #310
                        const float sub_17 = vertices.load((view * vertex_pitch) + (load_26 * 3LL)) - load_19;  // #312 #313 #314 #315 #328
                        const float sub_18 = vertices.load((view * vertex_pitch) + ((load_26 * 3LL) + 1LL)) - load_20;  // #317 #318 #319 #320 #321 #329
                        const float sub_19 = vertices.load((view * vertex_pitch) + ((load_26 * 3LL) + 2LL)) - load_21;  // #323 #324 #325 #326 #327 #330
                        const float sub_20 = (sub_15 * sub_19) - (sub_16 * sub_18);  // #331 #332 #333
                        const float sub_21 = (sub_16 * sub_17) - (sub_14 * sub_19);  // #334 #335 #336
                        const float sub_22 = (sub_14 * sub_18) - (sub_15 * sub_17);  // #337 #338 #339
                        const float area_squared = ((sub_20 * sub_20) + (sub_21 * sub_21)) + (sub_22 * sub_22);  // #340 #341 #342 #343 #344
                        normals.store(lane_1, (float)(sub_20));  // #346
                        normals.store(64 + lane_1, (float)(sub_21));  // #348 #349
                        normals.store(128 + lane_1, (float)(sub_22));  // #351 #352
                        const int32_t diffuse_1 = tex_ids.load(tid * 2);  // #354 #355
                        const int32_t emission_3 = tex_ids.load((tid * 2) + 1);  // #357 #358 #359
                        const bool cmp_10 = diffuse_1 >= 0;  // #360
                        bool choice_2_state = false;  // #3399
                        if (cmp_10) {  // #364
                            choice_2_state = true;  // #3400
                        } else {
                            choice_2_state = emission_3 >= 0;  // #361 #3401
                        }
                        const bool choice_2 = (bool)(choice_2_state);  // #3402
                        if (choice_2) {  // #804
                            const int32_t mod = ascrip::FloorMod<int32_t>(pixel, width);  // #365
                            const float rx = rays.load((view * ray_count) + mod);  // #367 #368 #369
                            const int32_t idiv_17 = pixel / width;  // #4626
                            const int32_t idiv_18 = pixel % width;  // #4627
                            const bool idiv_19 = idiv_18 != 0;  // #4628
                            const bool idiv_20 = pixel < 0;  // #4629
                            const bool idiv_21 = width < 0;  // #4630
                            const bool idiv_22 = idiv_20 != idiv_21;  // #4631
                            const bool idiv_23 = idiv_19 && idiv_22;  // #4632
                            const int32_t idiv_24 = (idiv_23) ? (1) : (0);  // #4633
                            const int32_t div = idiv_17 - idiv_24;  // #371
                            const int32_t add_59 = (width + 1) + div;  // #370 #372
                            const float ry = rays.load((view * ray_count) + add_59);  // #374 #375 #376
                            const float origin_dot = ((sub_20 * load_19) + (sub_21 * load_20)) + (sub_22 * load_21);  // #377 #378 #379 #380 #381
                            const float sub_23 = (sub_18 * sub_22) - (sub_19 * sub_21);  // #382 #383 #384
                            const float sub_24 = (sub_19 * sub_20) - (sub_17 * sub_22);  // #385 #386 #387
                            const float sub_25 = (sub_17 * sub_21) - (sub_18 * sub_20);  // #388 #389 #390
                            const float sub_26 = (sub_21 * sub_16) - (sub_22 * sub_15);  // #391 #392 #393
                            const float sub_27 = (sub_22 * sub_14) - (sub_20 * sub_16);  // #394 #395 #396
                            const float sub_28 = (sub_20 * sub_15) - (sub_21 * sub_14);  // #397 #398 #399
                            const float x_step = 1.0f / load;  // #400
                            const float y_step = 1.0f / load_1;  // #401
                            if (sapien_version == 2) {  // #402 #803
                                const float density = attributes.load((tid * 13) + 12);  // #404 #405 #406
                                const int32_t slot = tex_ids.load(tid * 2);  // #408 #409
                                if (slot >= 0) {  // #410 #427
                                    const int64_t width_1 = mip_widths.load(slot * mip_stride);  // #411 #413
                                    const int64_t height = mip_heights.load(slot * mip_stride);  // #414 #416
                                    const float per_axis = ((density * z) / load) * 0.5f;  // #417 #418 #419
                                    const float squared = (per_axis * per_axis) * (float)(width_1 * height);  // #420 #421 #422 #423
                                    rho.store(lane_1, (float)(max((float)(squared), (float)(1.0f))));  // #424 #426
                                }
                                const int32_t slot_1 = tex_ids.load((tid * 2) + 1);  // #429 #430 #431
                                if (slot_1 >= 0) {  // #432 #450
                                    const int64_t width_2 = mip_widths.load(slot_1 * mip_stride);  // #433 #435
                                    const int64_t height_1 = mip_heights.load(slot_1 * mip_stride);  // #436 #438
                                    const float per_axis_1 = ((density * z) / load) * 0.5f;  // #439 #440 #441
                                    const float squared_1 = (per_axis_1 * per_axis_1) * (float)(width_2 * height_1);  // #442 #443 #444 #445
                                    rho.store(64 + lane_1, (float)(max((float)(squared_1), (float)(1.0f))));  // #448 #446 #449
                                }
                                for (int32_t sample = 0; sample < 4; sample += 1) {  // #3423
                                    const bool cmp_15 = sample >= 2;  // #451
                                    float choice_3_state = 0.0f;  // #3403
                                    if (cmp_15) {  // #454
                                        choice_3_state = 0.25f;  // #3404
                                    } else {
                                        choice_3_state = -0.25f;  // #3405
                                    }
                                    const float choice_3 = (float)(choice_3_state);  // #3406
                                    const float sx = rx + (choice_3 * x_step);  // #455 #456
                                    const int32_t mod_1 = sample & 1;  // #457
                                    const bool cmp_16 = mod_1 != 0;  // #458
                                    float choice_4_state = 0.0f;  // #3407
                                    if (cmp_16) {  // #461
                                        choice_4_state = 0.25f;  // #3408
                                    } else {
                                        choice_4_state = -0.25f;  // #3409
                                    }
                                    const float choice_4 = (float)(choice_4_state);  // #3410
                                    const float sy = ry + (choice_4 * y_step);  // #462 #463
                                    const float denominator = ((sub_20 * sx) + (sub_21 * sy)) + (sub_22 * (float)(1.0f));  // #465 #466 #467 #464 #468 #469
                                    const bool cmp_17 = ((denominator) < 0 ? -(denominator) : (denominator)) > 1e-30f;  // #470 #471
                                    float choice_5_state = 0.0f;  // #3411
                                    if (cmp_17) {  // #474
                                        choice_5_state = denominator;  // #3412
                                    } else {
                                        choice_5_state = 1.0f;  // #3413
                                    }
                                    const float choice_5 = (float)(choice_5_state);  // #3414
                                    const float z_1 = origin_dot / choice_5;  // #475
                                    const float b = (float)(0.3333333333333333f);  // #476
                                    const float c = (float)(0.3333333333333333f);  // #477
                                    const bool cmp_18 = area_squared > 1e-30f;  // #478
                                    float b_2_state = 0.0f;  // #3415
                                    float c_2_state = 0.0f;  // #3416
                                    if (cmp_18) {  // #498
                                        const float sub_29 = (sx * z_1) - load_19;  // #479 #480
                                        const float sub_30 = (sy * z_1) - load_20;  // #481 #482
                                        const float sub_31 = z_1 - load_21;  // #483
                                        const float b_1 = (((sub_29 * sub_23) + (sub_30 * sub_24)) + (sub_31 * sub_25)) / area_squared;  // #484 #485 #486 #487 #488 #489
                                        const float c_1 = (((sub_29 * sub_26) + (sub_30 * sub_27)) + (sub_31 * sub_28)) / area_squared;  // #490 #491 #492 #493 #494 #495
                                        b_2_state = b_1;  // #3417
                                        c_2_state = c_1;  // #3418
                                    } else {
                                        b_2_state = b;  // #3419
                                        c_2_state = c;  // #3420
                                    }
                                    const float b_2 = (float)(b_2_state);  // #3421
                                    const float c_2 = (float)(c_2_state);  // #3422
                                    const float b_3 = min((float)(max((float)(b_2), (float)(0.0f))), (float)(1.0f));  // #499 #500
                                    const float c_3 = min((float)(max((float)(c_2), (float)(0.0f))), (float)(1.0f));  // #501 #502
                                    const float w = min((float)(max((float)((1.0f - b_3) - c_3), (float)(0.0f))), (float)(1.0f));  // #503 #504 #505 #506
                                    const float u = (w * attributes.load((tid * 13) + 6)) + (b_3 * attributes.load((tid * 13) + 8));  // #508 #509 #510 #511 #513 #514 #515 #516 #517
                                    const float v = (w * attributes.load((tid * 13) + 7)) + (b_3 * attributes.load((tid * 13) + 9));  // #519 #520 #521 #522 #524 #525 #526 #527 #528
                                    const float add_77 = v + (c_3 * attributes.load((tid * 13) + 11));  // #536 #537 #538 #539 #540
                                    const int32_t mul_131 = sample * 2;  // #541
                                    const int32_t mul_132 = sample * 128;  // #543
                                    coordinates.store(mul_132 + lane_1, (float)(u + (c_3 * attributes.load((tid * 13) + 10))));  // #544 #530 #531 #532 #533 #534 #545
                                    const int32_t mul_134 = mul_132 + 64;  // #549
                                    coordinates.store(mul_134 + lane_1, (float)(add_77));  // #550 #551 #547
                                }
                            } else {
                                const float b_4 = (float)(0.3333333333333333f);  // #554
                                const float c_4 = (float)(0.3333333333333333f);  // #555
                                const bool cmp_19 = area_squared > 0.0f;  // #556
                                float b_6_state = 0.0f;  // #3424
                                float c_6_state = 0.0f;  // #3425
                                if (cmp_19) {  // #576
                                    const float sub_34 = (rx * z) - load_19;  // #557 #558
                                    const float sub_35 = (ry * z) - load_20;  // #559 #560
                                    const float sub_36 = z - load_21;  // #561
                                    const float b_5 = (((sub_34 * sub_23) + (sub_35 * sub_24)) + (sub_36 * sub_25)) / area_squared;  // #562 #563 #564 #565 #566 #567
                                    const float c_5 = (((sub_34 * sub_26) + (sub_35 * sub_27)) + (sub_36 * sub_28)) / area_squared;  // #568 #569 #570 #571 #572 #573
                                    b_6_state = b_5;  // #3426
                                    c_6_state = c_5;  // #3427
                                } else {
                                    b_6_state = b_4;  // #3428
                                    c_6_state = c_4;  // #3429
                                }
                                const float b_6 = (float)(b_6_state);  // #3430
                                const float c_6 = (float)(c_6_state);  // #3431
                                const float b_7 = min((float)(max((float)(b_6), (float)(0.0f))), (float)(1.0f));  // #577 #578
                                const float c_7 = min((float)(max((float)(c_6), (float)(0.0f))), (float)(1.0f));  // #579 #580
                                const float w_1 = min((float)(max((float)((1.0f - b_7) - c_7), (float)(0.0f))), (float)(1.0f));  // #581 #582 #583 #584
                                const float u_1 = (w_1 * attributes.load((tid * 13) + 6)) + (b_7 * attributes.load((tid * 13) + 8));  // #586 #587 #588 #589 #591 #592 #593 #594 #595
                                const float v_1 = (w_1 * attributes.load((tid * 13) + 7)) + (b_7 * attributes.load((tid * 13) + 9));  // #597 #598 #599 #600 #602 #603 #604 #605 #606
                                const float add_92 = v_1 + (c_7 * attributes.load((tid * 13) + 11));  // #614 #615 #616 #617 #618
                                coordinates.store(lane_1, (float)(u_1 + (c_7 * attributes.load((tid * 13) + 10))));  // #608 #609 #610 #611 #612 #620
                                coordinates.store(64 + lane_1, (float)(add_92));  // #622 #623
                                const float denominator_1 = ((sub_20 * rx) + (sub_21 * ry)) + (sub_22 * (float)(1.0f));  // #625 #626 #627 #624 #628 #629
                                const bool cmp_20 = ((denominator_1) < 0 ? -(denominator_1) : (denominator_1)) > 1e-30f;  // #630 #631
                                float choice_6_state = 0.0f;  // #3432
                                if (cmp_20) {  // #634
                                    choice_6_state = denominator_1;  // #3433
                                } else {
                                    choice_6_state = 1.0f;  // #3434
                                }
                                const float choice_6 = (float)(choice_6_state);  // #3435
                                const float center = origin_dot / choice_6;  // #635
                                const float denominator_2 = ((sub_20 * (rx + x_step)) + (sub_21 * ry)) + (sub_22 * (float)(1.0f));  // #636 #638 #639 #640 #637 #641 #642
                                const bool cmp_21 = ((denominator_2) < 0 ? -(denominator_2) : (denominator_2)) > 1e-30f;  // #643 #644
                                float choice_7_state = 0.0f;  // #3436
                                if (cmp_21) {  // #647
                                    choice_7_state = denominator_2;  // #3437
                                } else {
                                    choice_7_state = 1.0f;  // #3438
                                }
                                const float choice_7 = (float)(choice_7_state);  // #3439
                                const float right = origin_dot / choice_7;  // #648
                                const float denominator_3 = ((sub_20 * rx) + (sub_21 * (ry + y_step))) + (sub_22 * (float)(1.0f));  // #651 #649 #652 #653 #650 #654 #655
                                const bool cmp_22 = ((denominator_3) < 0 ? -(denominator_3) : (denominator_3)) > 1e-30f;  // #656 #657
                                float choice_8_state = 0.0f;  // #3440
                                if (cmp_22) {  // #660
                                    choice_8_state = denominator_3;  // #3441
                                } else {
                                    choice_8_state = 1.0f;  // #3442
                                }
                                const float choice_8 = (float)(choice_8_state);  // #3443
                                const float below = origin_dot / choice_8;  // #661
                                const float b_8 = (float)(0.3333333333333333f);  // #662
                                const float c_8 = (float)(0.3333333333333333f);  // #663
                                const bool cmp_23 = area_squared > 0.0f;  // #664
                                float b_10_state = 0.0f;  // #3444
                                float c_10_state = 0.0f;  // #3445
                                if (cmp_23) {  // #684
                                    const float sub_39 = (rx * center) - load_19;  // #665 #666
                                    const float sub_40 = (ry * center) - load_20;  // #667 #668
                                    const float sub_41 = center - load_21;  // #669
                                    const float b_9 = (((sub_39 * sub_23) + (sub_40 * sub_24)) + (sub_41 * sub_25)) / area_squared;  // #670 #671 #672 #673 #674 #675
                                    const float c_9 = (((sub_39 * sub_26) + (sub_40 * sub_27)) + (sub_41 * sub_28)) / area_squared;  // #676 #677 #678 #679 #680 #681
                                    b_10_state = b_9;  // #3446
                                    c_10_state = c_9;  // #3447
                                } else {
                                    b_10_state = b_8;  // #3448
                                    c_10_state = c_8;  // #3449
                                }
                                const float b_10 = (float)(b_10_state);  // #3450
                                const float c_10 = (float)(c_10_state);  // #3451
                                const float add_103 = rx + x_step;  // #685
                                const float b_11 = (float)(0.3333333333333333f);  // #686
                                const float c_11 = (float)(0.3333333333333333f);  // #687
                                const bool cmp_24 = area_squared > 0.0f;  // #688
                                float b_13_state = 0.0f;  // #3452
                                float c_13_state = 0.0f;  // #3453
                                if (cmp_24) {  // #708
                                    const float sub_42 = (add_103 * right) - load_19;  // #689 #690
                                    const float sub_43 = (ry * right) - load_20;  // #691 #692
                                    const float sub_44 = right - load_21;  // #693
                                    const float b_12 = (((sub_42 * sub_23) + (sub_43 * sub_24)) + (sub_44 * sub_25)) / area_squared;  // #694 #695 #696 #697 #698 #699
                                    const float c_12 = (((sub_42 * sub_26) + (sub_43 * sub_27)) + (sub_44 * sub_28)) / area_squared;  // #700 #701 #702 #703 #704 #705
                                    b_13_state = b_12;  // #3454
                                    c_13_state = c_12;  // #3455
                                } else {
                                    b_13_state = b_11;  // #3456
                                    c_13_state = c_11;  // #3457
                                }
                                const float b_13 = (float)(b_13_state);  // #3458
                                const float c_13 = (float)(c_13_state);  // #3459
                                const float add_108 = ry + y_step;  // #709
                                const float b_14 = (float)(0.3333333333333333f);  // #710
                                const float c_14 = (float)(0.3333333333333333f);  // #711
                                const bool cmp_25 = area_squared > 0.0f;  // #712
                                float b_16_state = 0.0f;  // #3460
                                float c_16_state = 0.0f;  // #3461
                                if (cmp_25) {  // #732
                                    const float sub_45 = (rx * below) - load_19;  // #713 #714
                                    const float sub_46 = (add_108 * below) - load_20;  // #715 #716
                                    const float sub_47 = below - load_21;  // #717
                                    const float b_15 = (((sub_45 * sub_23) + (sub_46 * sub_24)) + (sub_47 * sub_25)) / area_squared;  // #718 #719 #720 #721 #722 #723
                                    const float c_15 = (((sub_45 * sub_26) + (sub_46 * sub_27)) + (sub_47 * sub_28)) / area_squared;  // #724 #725 #726 #727 #728 #729
                                    b_16_state = b_15;  // #3462
                                    c_16_state = c_15;  // #3463
                                } else {
                                    b_16_state = b_14;  // #3464
                                    c_16_state = c_14;  // #3465
                                }
                                const float b_16 = (float)(b_16_state);  // #3466
                                const float c_16 = (float)(c_16_state);  // #3467
                                const float u0 = attributes.load((tid * 13) + 6);  // #734 #735 #736
                                const float v0 = attributes.load((tid * 13) + 7);  // #738 #739 #740
                                const float u1 = attributes.load((tid * 13) + 8) - u0;  // #742 #743 #744 #745
                                const float v1 = attributes.load((tid * 13) + 9) - v0;  // #747 #748 #749 #750
                                const float u2 = attributes.load((tid * 13) + 10) - u0;  // #752 #753 #754 #755
                                const float v2 = attributes.load((tid * 13) + 11) - v0;  // #757 #758 #759 #760
                                const float width_3 = (float)(mip_widths.load(diffuse_1 * mip_stride));  // #781 #783 #784
                                const float height_2 = (float)(mip_heights.load(diffuse_1 * mip_stride));  // #785 #787 #788
                                const float size = max((float)((((((b_13 - b_10) * u1) + ((c_13 - c_10) * u2)) * width_3) * ((((b_13 - b_10) * u1) + ((c_13 - c_10) * u2)) * width_3)) + (((((b_13 - b_10) * v1) + ((c_13 - c_10) * v2)) * height_2) * ((((b_13 - b_10) * v1) + ((c_13 - c_10) * v2)) * height_2))), (float)((((((b_16 - b_10) * u1) + ((c_16 - c_10) * u2)) * width_3) * ((((b_16 - b_10) * u1) + ((c_16 - c_10) * u2)) * width_3)) + (((((b_16 - b_10) * v1) + ((c_16 - c_10) * v2)) * height_2) * ((((b_16 - b_10) * v1) + ((c_16 - c_10) * v2)) * height_2))));  // #761 #762 #763 #764 #765 #789 #793 #766 #767 #768 #769 #770 #790 #794 #795 #771 #772 #773 #774 #775 #791 #796 #776 #777 #778 #779 #780 #792 #797 #798 #799
                                rho.store(lane_1, (float)(max((float)(size), (float)(1.0f))));  // #800 #802
                            }
                        }
                        invalid_face_1_state = invalid_face_carry;  // #3468
                    } else {
                        invalid_face_1_state = 1;  // #3469
                    }
                    invalid_face_2_state = (int32_t)(invalid_face_1_state);  // #3470 #3471
                } else {
                    invalid_face_2_state = invalid_face_carry;  // #3472
                }
                invalid_face_3_state = (int32_t)(invalid_face_2_state);  // #3473 #3474
            }
            invalid_face_4_state = (int32_t)(invalid_face_3_state);  // #3476 #3477
        } else {
            invalid_face_4_state = 0;  // #3478
        }
        const int32_t invalid_face_4 = (int32_t)(invalid_face_4_state);  // #3479
        PipeBarrier<PIPE_ALL>();  // #816
        const Tensor<float, Position::UB> view_11 = colors[192];  // #817
        const Tensor<float, Position::UB> view_12 = work;  // #818
        const Tensor<float, Position::UB> view_13 = normals;  // #819
        const Tensor<float, Position::UB> view_14 = normals;  // #820
        SetMaskCount();  // #821
        SetVectorMask(64);  // #821
        vmul(view_12.ptr(), view_13.ptr(), view_14.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #821
        SetMaskNorm();  // #821
        ResetMask();  // #821
        const Tensor<float, Position::UB> view_15 = work[64];  // #822
        const Tensor<float, Position::UB> view_16 = normals[64];  // #823
        const Tensor<float, Position::UB> view_17 = normals[64];  // #824
        PipeBarrier<PIPE_V>();  // c220: V-V hazard #825
        SetMaskCount();  // #825
        SetVectorMask(64);  // #825
        vmul(view_15.ptr(), view_16.ptr(), view_17.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #825
        SetMaskNorm();  // #825
        ResetMask();  // #825
        const Tensor<float, Position::UB> view_18 = work[128];  // #826
        const Tensor<float, Position::UB> view_19 = normals[128];  // #827
        const Tensor<float, Position::UB> view_20 = normals[128];  // #828
        PipeBarrier<PIPE_V>();  // c220: V-V hazard #829
        SetMaskCount();  // #829
        SetVectorMask(64);  // #829
        vmul(view_18.ptr(), view_19.ptr(), view_20.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #829
        SetMaskNorm();  // #829
        ResetMask();  // #829
        PipeBarrier<PIPE_V>();  // #830
        const Tensor<float, Position::UB> view_21 = work;  // #831
        const Tensor<float, Position::UB> view_22 = work[64];  // #832
        SetMaskCount();  // #833
        SetVectorMask(64);  // #833
        vadd(view_11.ptr(), view_21.ptr(), view_22.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #833
        SetMaskNorm();  // #833
        ResetMask();  // #833
        PipeBarrier<PIPE_V>();  // #834
        const Tensor<float, Position::UB> view_23 = work[128];  // #835
        SetMaskCount();  // #836
        SetVectorMask(64);  // #836
        vadd(view_11.ptr(), view_11.ptr(), view_23.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #836
        SetMaskNorm();  // #836
        ResetMask();  // #836
        PipeBarrier<PIPE_V>();  // #837
        SetMaskCount();  // #838
        SetVectorMask(64);  // #838
        vsqrt(view_11.ptr(), view_11.ptr(), (uint8_t)(1), (uint16_t)1, (uint16_t)1, (uint8_t)0, (uint8_t)0);  // #838
        SetMaskNorm();  // #838
        ResetMask();  // #838
        PipeBarrier<PIPE_V>();  // #839
        SetMaskCount();  // #840
        SetVectorMask(64);  // #840
        vmaxs(view_11.ptr(), view_11.ptr(), (float)(1e-12f), (uint8_t)(1), (uint16_t)1, (uint16_t)1, (uint8_t)0, (uint8_t)0, false, false);  // #840
        SetMaskNorm();  // #840
        ResetMask();  // #840
        PipeBarrier<PIPE_V>();  // #841
        const Tensor<float, Position::UB> view_24 = unit;  // #842
        const Tensor<float, Position::UB> view_25 = normals;  // #843
        SetMaskCount();  // #844
        SetVectorMask(64);  // #844
        vdiv(view_24.ptr(), view_25.ptr(), view_11.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #844
        SetMaskNorm();  // #844
        ResetMask();  // #844
        const Tensor<float, Position::UB> view_26 = unit[64];  // #845
        const Tensor<float, Position::UB> view_27 = normals[64];  // #846
        PipeBarrier<PIPE_V>();  // c220: V-V hazard #847
        SetMaskCount();  // #847
        SetVectorMask(64);  // #847
        vdiv(view_26.ptr(), view_27.ptr(), view_11.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #847
        SetMaskNorm();  // #847
        ResetMask();  // #847
        const Tensor<float, Position::UB> view_28 = unit[128];  // #848
        const Tensor<float, Position::UB> view_29 = normals[128];  // #849
        PipeBarrier<PIPE_V>();  // c220: V-V hazard #850
        SetMaskCount();  // #850
        SetVectorMask(64);  // #850
        vdiv(view_28.ptr(), view_29.ptr(), view_11.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #850
        SetMaskNorm();  // #850
        ResetMask();  // #850
        PipeBarrier<PIPE_V>();  // #851
        const Tensor<float, Position::UB> view_30 = work;  // #852
        const Tensor<float, Position::UB> view_31 = unit;  // #853
        SetMaskCount();  // #854
        SetVectorMask(64);  // #854
        vmuls(view_30.ptr(), view_31.ptr(), (float)(load_2), (uint8_t)(1), (uint16_t)1, (uint16_t)1, (uint16_t)0, (uint16_t)0);  // #854
        SetMaskNorm();  // #854
        ResetMask();  // #854
        const Tensor<float, Position::UB> view_32 = work[64];  // #855
        const Tensor<float, Position::UB> view_33 = unit[64];  // #856
        PipeBarrier<PIPE_V>();  // c220: V-V hazard #857
        SetMaskCount();  // #857
        SetVectorMask(64);  // #857
        vmuls(view_32.ptr(), view_33.ptr(), (float)(load_3), (uint8_t)(1), (uint16_t)1, (uint16_t)1, (uint16_t)0, (uint16_t)0);  // #857
        SetMaskNorm();  // #857
        ResetMask();  // #857
        const Tensor<float, Position::UB> view_34 = work[128];  // #858
        const Tensor<float, Position::UB> view_35 = unit[128];  // #859
        PipeBarrier<PIPE_V>();  // c220: V-V hazard #860
        SetMaskCount();  // #860
        SetVectorMask(64);  // #860
        vmuls(view_34.ptr(), view_35.ptr(), (float)(load_4), (uint8_t)(1), (uint16_t)1, (uint16_t)1, (uint16_t)0, (uint16_t)0);  // #860
        SetMaskNorm();  // #860
        ResetMask();  // #860
        PipeBarrier<PIPE_V>();  // #861
        const Tensor<float, Position::UB> view_36 = work;  // #862
        const Tensor<float, Position::UB> view_37 = work[64];  // #863
        SetMaskCount();  // #864
        SetVectorMask(64);  // #864
        vadd(view_11.ptr(), view_36.ptr(), view_37.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #864
        SetMaskNorm();  // #864
        ResetMask();  // #864
        PipeBarrier<PIPE_V>();  // #865
        const Tensor<float, Position::UB> view_38 = work[128];  // #866
        SetMaskCount();  // #867
        SetVectorMask(64);  // #867
        vadd(view_11.ptr(), view_11.ptr(), view_38.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #867
        SetMaskNorm();  // #867
        ResetMask();  // #867
        PipeBarrier<PIPE_V>();  // #868
        SetMaskCount();  // #869
        SetVectorMask(64);  // #869
        vabs(view_11.ptr(), view_11.ptr(), (uint8_t)(1), (uint16_t)1, (uint16_t)1, (uint8_t)0, (uint8_t)0);  // #869
        SetMaskNorm();  // #869
        ResetMask();  // #869
        PipeBarrier<PIPE_V>();  // #870
        SetMaskCount();  // #871
        SetVectorMask(64);  // #871
        vmuls(view_11.ptr(), view_11.ptr(), (float)(0.7f), (uint8_t)(1), (uint16_t)1, (uint16_t)1, (uint16_t)0, (uint16_t)0);  // #871
        SetMaskNorm();  // #871
        ResetMask();  // #871
        PipeBarrier<PIPE_V>();  // #872
        SetMaskCount();  // #873
        SetVectorMask(64);  // #873
        vadds(view_11.ptr(), view_11.ptr(), (float)(0.3f), (uint8_t)(1), (uint16_t)1, (uint16_t)1, (uint16_t)0, (uint16_t)0);  // #873
        SetMaskNorm();  // #873
        ResetMask();  // #873
        PipeBarrier<PIPE_V>();  // #874
        if (!(solid_3)) {  // #875 #880
            SetMaskCount();  // #876
            SetVectorMask(128);  // #876
            vsqrt(rho.ptr(), rho.ptr(), (uint8_t)(2), (uint16_t)1, (uint16_t)1, (uint8_t)8, (uint8_t)8);  // #876
            SetMaskNorm();  // #876
            ResetMask();  // #876
            PipeBarrier<PIPE_V>();  // #877
            SetMaskCount();  // #878
            SetVectorMask(128);  // #878
            vln(rho.ptr(), rho.ptr(), (uint8_t)(2), (uint16_t)1, (uint16_t)1, (uint8_t)8, (uint8_t)8);  // #878
            SetMaskNorm();  // #878
            ResetMask();  // #878
            PipeBarrier<PIPE_ALL>();  // #879
        }
        const bool not_3 = !(solid_3);  // #882
        bool choice_10_state = false;  // #3480
        if (not_3) {  // #890
            const bool cmp_26 = uniform_3 >= 0;  // #883
            bool choice_9_state = false;  // #3481
            if (cmp_26) {  // #887
                choice_9_state = sapien_version == 2;  // #884 #3482
            } else {
                choice_9_state = false;  // #3483
            }
            choice_10_state = (bool)(choice_9_state);  // #3484 #3485
        } else {
            choice_10_state = false;  // #3486
        }
        const bool choice_10 = (bool)(choice_10_state);  // #3487
        bool sampled_1_state = false;  // #3488
        if (choice_10) {  // #1372
            const int32_t slot_2 = tex_ids.load(uniform_3 * 2);  // #892 #893
            const int32_t emissive_1 = tex_ids.load((uniform_3 * 2) + 1);  // #895 #896 #897
            const bool cmp_28 = slot_2 >= 0;  // #898
            bool choice_11_state = false;  // #3489
            if (cmp_28) {  // #902
                choice_11_state = emissive_1 < 0;  // #899 #3490
            } else {
                choice_11_state = false;  // #3491
            }
            const bool choice_11 = (bool)(choice_11_state);  // #3492
            bool sampled_state = false;  // #3493
            if (choice_11) {  // #1369
                const int32_t index = slot_2 * mip_stride;  // #903
                const int64_t w_2 = mip_widths.load(index);  // #905
                const int64_t h = mip_heights.load(index);  // #907
                const int64_t start = mip_offsets.load(index);  // #909
                const bool cmp_30 = w_2 > 0LL;  // #910
                bool choice_15_state = false;  // #3494
                if (cmp_30) {  // #929
                    const bool cmp_31 = h > 0LL;  // #911
                    bool choice_14_state = false;  // #3495
                    if (cmp_31) {  // #926
                        const int64_t mul_214 = w_2 * h;  // #912
                        const bool cmp_32 = mul_214 < 2147483648LL;  // #913
                        bool choice_13_state = false;  // #3496
                        if (cmp_32) {  // #923
                            const bool cmp_33 = start >= 0LL;  // #914
                            bool choice_12_state = false;  // #3497
                            if (cmp_33) {  // #920
                                choice_12_state = (start + mul_214) <= texels;  // #916 #917 #3498
                            } else {
                                choice_12_state = false;  // #3499
                            }
                            choice_13_state = (bool)(choice_12_state);  // #3500 #3501
                        } else {
                            choice_13_state = false;  // #3502
                        }
                        choice_14_state = (bool)(choice_13_state);  // #3503 #3504
                    } else {
                        choice_14_state = false;  // #3505
                    }
                    choice_15_state = (bool)(choice_14_state);  // #3506 #3507
                } else {
                    choice_15_state = false;  // #3508
                }
                const bool choice_15 = (bool)(choice_15_state);  // #3509
                bool done_1_state = false;  // #3510
                if (choice_15) {  // #1366
                    const Tensor<float, Position::UB> view_39 = tap_values;  // #930
                    const Tensor<float, Position::UB> view_40 = rho;  // #931
                    vcmax(view_39.ptr(), view_40.ptr(), (uint8_t)(1), 1, 1, 0, Order_t::ONLY_VALUE);  // #932
                    PipeBarrier<PIPE_ALL>();  // #933
                    const bool level0 = tap_values.load(0) == 0.0f;  // #935 #936
                    const Tensor<uint64_t, Position::UB> mask_words = rect_mask.as<uint64_t>();  // #939
                    bool level0_6_state = false;  // #3511
                    int64_t max_x_3_state = 0LL;  // #3512
                    int64_t max_y_3_state = 0LL;  // #3513
                    int64_t min_x_3_state = 0LL;  // #3514
                    int64_t min_y_3_state = 0LL;  // #3515
                    if (level0) {  // #1065
                        const Tensor<int32_t, Position::UB> floors = rect_offsets.as<int32_t>();  // #940
                        bool level0_5_state = level0;  // #3516
                        int64_t max_x_2_state = -1LL;  // #3517
                        int64_t max_y_2_state = -1LL;  // #3518
                        int64_t min_x_2_state = w_2;  // #3519
                        int64_t min_y_2_state = h;  // #3520
                        for (int32_t sample_1 = 0; sample_1 < 4; sample_1 += 1) {  // #3571
                            const bool level0_carry = (bool)(level0_5_state);  // #3521
                            const int64_t max_x_carry = (int64_t)(max_x_2_state);  // #3522
                            const int64_t max_y_carry = (int64_t)(max_y_2_state);  // #3523
                            const int64_t min_x_carry = (int64_t)(min_x_2_state);  // #3524
                            const int64_t min_y_carry = (int64_t)(min_y_2_state);  // #3525
                            const int32_t mul_216 = sample_1 * 2;  // #941
                            const Tensor<float, Position::UB> source = coordinates[(mul_216 * 64)];  // #943
                            const Tensor<float, Position::UB> fraction = rect_weights[(mul_216 * 64)];  // #946
                            const Tensor<float, Position::UB> position = rect_coords[(mul_216 * 64)];  // #949
                            const Tensor<float, Position::UB> value = tap_values[128];  // #950
                            PipeBarrier<PIPE_V>();  // c220: V-V hazard #951
                            SetMaskCount();  // #951
                            SetVectorMask(64);  // #951
                            vabs(value.ptr(), source.ptr(), (uint8_t)(1), (uint16_t)1, (uint16_t)1, (uint8_t)0, (uint8_t)0);  // #951
                            SetMaskNorm();  // #951
                            ResetMask();  // #951
                            PipeBarrier<PIPE_V>();  // #952
                            vcmpvs_le((__ubuf__ uint8_t*)(rect_mask.ptr()), value.ptr(), (float)(32768.0f), (uint8_t)(1), (uint16_t)0, (uint16_t)1, (uint16_t)0, (uint16_t)0);  // #953
                            PipeBarrier<PIPE_ALL>();  // #954
                            const Tensor<uint64_t, Position::UB> point_91 = rect_mask.as<uint64_t>();  // #955
                            const bool safe = point_91.load(0) == ~(0);  // #956 #958 #959
                            bool level0_2_state = false;  // #3526
                            int64_t max_x_1_state = 0LL;  // #3527
                            int64_t min_x_1_state = 0LL;  // #3528
                            if (safe) {  // #1000
                                SetMaskCount();  // #960
                                SetVectorMask(64);  // #960
                                vconv_f322s32f(floors.ptr(), source.ptr(), (uint8_t)(1), (uint16_t)1, (uint16_t)1, (uint16_t)8, (uint16_t)8);  // #960
                                SetMaskNorm();  // #960
                                ResetMask();  // #960
                                PipeBarrier<PIPE_V>();  // #961
                                SetMaskCount();  // #962
                                SetVectorMask(64);  // #962
                                vconv_s322f32(value.ptr(), floors.ptr(), (uint8_t)(1), (uint16_t)1, (uint16_t)1, (uint16_t)8, (uint16_t)8);  // #962
                                SetMaskNorm();  // #962
                                ResetMask();  // #962
                                PipeBarrier<PIPE_V>();  // #963
                                SetMaskCount();  // #964
                                SetVectorMask(64);  // #964
                                vsub(value.ptr(), source.ptr(), value.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #964
                                SetMaskNorm();  // #964
                                ResetMask();  // #964
                                PipeBarrier<PIPE_V>();  // #965
                                SetMaskCount();  // #966 #967
                                SetVectorMask(64);  // #967
                                vmuls(value.ptr(), value.ptr(), (float)((float)(w_2)), (uint8_t)(1), (uint16_t)1, (uint16_t)1, (uint16_t)0, (uint16_t)0);  // #967
                                SetMaskNorm();  // #967
                                ResetMask();  // #967
                                PipeBarrier<PIPE_V>();  // #968
                                SetMaskCount();  // #969
                                SetVectorMask(64);  // #969
                                vadds(value.ptr(), value.ptr(), (float)(-0.5f), (uint8_t)(1), (uint16_t)1, (uint16_t)1, (uint16_t)0, (uint16_t)0);  // #969
                                SetMaskNorm();  // #969
                                ResetMask();  // #969
                                PipeBarrier<PIPE_V>();  // #970
                                SetMaskCount();  // #971
                                SetVectorMask(64);  // #971
                                vconv_f322s32f(floors.ptr(), value.ptr(), (uint8_t)(1), (uint16_t)1, (uint16_t)1, (uint16_t)8, (uint16_t)8);  // #971
                                SetMaskNorm();  // #971
                                ResetMask();  // #971
                                PipeBarrier<PIPE_V>();  // #972
                                SetMaskCount();  // #973
                                SetVectorMask(64);  // #973
                                vconv_s322f32(position.ptr(), floors.ptr(), (uint8_t)(1), (uint16_t)1, (uint16_t)1, (uint16_t)8, (uint16_t)8);  // #973
                                SetMaskNorm();  // #973
                                ResetMask();  // #973
                                PipeBarrier<PIPE_V>();  // #974
                                SetMaskCount();  // #975
                                SetVectorMask(64);  // #975
                                vsub(fraction.ptr(), value.ptr(), position.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #975
                                SetMaskNorm();  // #975
                                ResetMask();  // #975
                                const Tensor<float, Position::UB> view_41 = tap_values;  // #976
                                PipeBarrier<PIPE_V>();  // c220: V-V hazard #977
                                vcmin(view_41.ptr(), position.ptr(), (uint8_t)(1), 1, 1, 0, Order_t::ONLY_VALUE);  // #977
                                const Tensor<float, Position::UB> view_42 = tap_values[64];  // #978
                                PipeBarrier<PIPE_V>();  // c220: V-V hazard #979
                                vcmax(view_42.ptr(), position.ptr(), (uint8_t)(1), 1, 1, 0, Order_t::ONLY_VALUE);  // #979
                                PipeBarrier<PIPE_ALL>();  // #980
                                const int64_t min_axis = (int64_t)(tap_values.load(0));  // #982 #983
                                const int64_t max_axis = 1LL + (int64_t)(tap_values.load(64));  // #985 #986 #987
                                const int64_t min_x = Min(min_x_carry, min_axis);  // #988
                                const int64_t max_x = Max(max_x_carry, max_axis);  // #989
                                bool level0_1_state = false;  // #3529
                                if (level0_carry) {  // #997
                                    const bool cmp_35 = min_axis >= 0LL;  // #990
                                    bool choice_16_state = false;  // #3530
                                    if (cmp_35) {  // #994
                                        choice_16_state = max_axis < w_2;  // #991 #3531
                                    } else {
                                        choice_16_state = cmp_35;  // #3532
                                    }
                                    level0_1_state = (bool)(choice_16_state);  // #3533 #3534
                                } else {
                                    level0_1_state = level0_carry;  // #3535
                                }
                                level0_2_state = (bool)(level0_1_state);  // #3536 #3537
                                max_x_1_state = max_x;  // #3538
                                min_x_1_state = min_x;  // #3539
                            } else {
                                level0_2_state = false;  // #3540
                                max_x_1_state = max_x_carry;  // #3541
                                min_x_1_state = min_x_carry;  // #3542
                            }
                            const bool level0_2 = (bool)(level0_2_state);  // #3543
                            const int64_t max_x_1 = (int64_t)(max_x_1_state);  // #3544
                            const int64_t min_x_1 = (int64_t)(min_x_1_state);  // #3545
                            const int32_t add_130 = (sample_1 * 2) + 1;  // #1001 #1002
                            const Tensor<float, Position::UB> source_1 = coordinates[(add_130 * 64)];  // #1003
                            const Tensor<float, Position::UB> fraction_1 = rect_weights[(add_130 * 64)];  // #1006
                            const Tensor<float, Position::UB> position_1 = rect_coords[(add_130 * 64)];  // #1009
                            const Tensor<float, Position::UB> value_1 = tap_values[128];  // #1010
                            SetMaskCount();  // #1011
                            SetVectorMask(64);  // #1011
                            vabs(value_1.ptr(), source_1.ptr(), (uint8_t)(1), (uint16_t)1, (uint16_t)1, (uint8_t)0, (uint8_t)0);  // #1011
                            SetMaskNorm();  // #1011
                            ResetMask();  // #1011
                            PipeBarrier<PIPE_V>();  // #1012
                            vcmpvs_le((__ubuf__ uint8_t*)(rect_mask.ptr()), value_1.ptr(), (float)(32768.0f), (uint8_t)(1), (uint16_t)0, (uint16_t)1, (uint16_t)0, (uint16_t)0);  // #1013
                            PipeBarrier<PIPE_ALL>();  // #1014
                            const Tensor<uint64_t, Position::UB> point_94 = rect_mask.as<uint64_t>();  // #1015
                            const bool safe_1 = point_94.load(0) == ~(0);  // #1016 #1018 #1019
                            bool level0_4_state = false;  // #3546
                            int64_t max_y_1_state = 0LL;  // #3547
                            int64_t min_y_1_state = 0LL;  // #3548
                            if (safe_1) {  // #1060
                                SetMaskCount();  // #1020
                                SetVectorMask(64);  // #1020
                                vconv_f322s32f(floors.ptr(), source_1.ptr(), (uint8_t)(1), (uint16_t)1, (uint16_t)1, (uint16_t)8, (uint16_t)8);  // #1020
                                SetMaskNorm();  // #1020
                                ResetMask();  // #1020
                                PipeBarrier<PIPE_V>();  // #1021
                                SetMaskCount();  // #1022
                                SetVectorMask(64);  // #1022
                                vconv_s322f32(value_1.ptr(), floors.ptr(), (uint8_t)(1), (uint16_t)1, (uint16_t)1, (uint16_t)8, (uint16_t)8);  // #1022
                                SetMaskNorm();  // #1022
                                ResetMask();  // #1022
                                PipeBarrier<PIPE_V>();  // #1023
                                SetMaskCount();  // #1024
                                SetVectorMask(64);  // #1024
                                vsub(value_1.ptr(), source_1.ptr(), value_1.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #1024
                                SetMaskNorm();  // #1024
                                ResetMask();  // #1024
                                PipeBarrier<PIPE_V>();  // #1025
                                SetMaskCount();  // #1026 #1027
                                SetVectorMask(64);  // #1027
                                vmuls(value_1.ptr(), value_1.ptr(), (float)((float)(h)), (uint8_t)(1), (uint16_t)1, (uint16_t)1, (uint16_t)0, (uint16_t)0);  // #1027
                                SetMaskNorm();  // #1027
                                ResetMask();  // #1027
                                PipeBarrier<PIPE_V>();  // #1028
                                SetMaskCount();  // #1029
                                SetVectorMask(64);  // #1029
                                vadds(value_1.ptr(), value_1.ptr(), (float)(-0.5f), (uint8_t)(1), (uint16_t)1, (uint16_t)1, (uint16_t)0, (uint16_t)0);  // #1029
                                SetMaskNorm();  // #1029
                                ResetMask();  // #1029
                                PipeBarrier<PIPE_V>();  // #1030
                                SetMaskCount();  // #1031
                                SetVectorMask(64);  // #1031
                                vconv_f322s32f(floors.ptr(), value_1.ptr(), (uint8_t)(1), (uint16_t)1, (uint16_t)1, (uint16_t)8, (uint16_t)8);  // #1031
                                SetMaskNorm();  // #1031
                                ResetMask();  // #1031
                                PipeBarrier<PIPE_V>();  // #1032
                                SetMaskCount();  // #1033
                                SetVectorMask(64);  // #1033
                                vconv_s322f32(position_1.ptr(), floors.ptr(), (uint8_t)(1), (uint16_t)1, (uint16_t)1, (uint16_t)8, (uint16_t)8);  // #1033
                                SetMaskNorm();  // #1033
                                ResetMask();  // #1033
                                PipeBarrier<PIPE_V>();  // #1034
                                SetMaskCount();  // #1035
                                SetVectorMask(64);  // #1035
                                vsub(fraction_1.ptr(), value_1.ptr(), position_1.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #1035
                                SetMaskNorm();  // #1035
                                ResetMask();  // #1035
                                const Tensor<float, Position::UB> view_43 = tap_values;  // #1036
                                PipeBarrier<PIPE_V>();  // c220: V-V hazard #1037
                                vcmin(view_43.ptr(), position_1.ptr(), (uint8_t)(1), 1, 1, 0, Order_t::ONLY_VALUE);  // #1037
                                const Tensor<float, Position::UB> view_44 = tap_values[64];  // #1038
                                PipeBarrier<PIPE_V>();  // c220: V-V hazard #1039
                                vcmax(view_44.ptr(), position_1.ptr(), (uint8_t)(1), 1, 1, 0, Order_t::ONLY_VALUE);  // #1039
                                PipeBarrier<PIPE_ALL>();  // #1040
                                const int64_t min_axis_1 = (int64_t)(tap_values.load(0));  // #1042 #1043
                                const int64_t max_axis_1 = 1LL + (int64_t)(tap_values.load(64));  // #1045 #1046 #1047
                                const int64_t min_y = Min(min_y_carry, min_axis_1);  // #1048
                                const int64_t max_y = Max(max_y_carry, max_axis_1);  // #1049
                                bool level0_3_state = false;  // #3549
                                if (level0_2) {  // #1057
                                    const bool cmp_37 = min_axis_1 >= 0LL;  // #1050
                                    bool choice_17_state = false;  // #3550
                                    if (cmp_37) {  // #1054
                                        choice_17_state = max_axis_1 < h;  // #1051 #3551
                                    } else {
                                        choice_17_state = cmp_37;  // #3552
                                    }
                                    level0_3_state = (bool)(choice_17_state);  // #3553 #3554
                                } else {
                                    level0_3_state = level0_2;  // #3555
                                }
                                level0_4_state = (bool)(level0_3_state);  // #3556 #3557
                                max_y_1_state = max_y;  // #3558
                                min_y_1_state = min_y;  // #3559
                            } else {
                                level0_4_state = false;  // #3560
                                max_y_1_state = max_y_carry;  // #3561
                                min_y_1_state = min_y_carry;  // #3562
                            }
                            const bool level0_4 = (bool)(level0_4_state);  // #3563
                            const int64_t max_y_1 = (int64_t)(max_y_1_state);  // #3564
                            const int64_t min_y_1 = (int64_t)(min_y_1_state);  // #3565
                            level0_5_state = level0_4;  // #3566
                            max_x_2_state = max_x_1;  // #3567
                            max_y_2_state = max_y_1;  // #3568
                            min_x_2_state = min_x_1;  // #3569
                            min_y_2_state = min_y_1;  // #3570
                        }
                        const bool level0_5 = (bool)(level0_5_state);  // #3572
                        const int64_t max_x_2 = (int64_t)(max_x_2_state);  // #3573
                        const int64_t max_y_2 = (int64_t)(max_y_2_state);  // #3574
                        const int64_t min_x_2 = (int64_t)(min_x_2_state);  // #3575
                        const int64_t min_y_2 = (int64_t)(min_y_2_state);  // #3576
                        level0_6_state = level0_5;  // #3577
                        max_x_3_state = max_x_2;  // #3578
                        max_y_3_state = max_y_2;  // #3579
                        min_x_3_state = min_x_2;  // #3580
                        min_y_3_state = min_y_2;  // #3581
                    } else {
                        level0_6_state = level0;  // #3582
                        max_x_3_state = -1LL;  // #3583
                        max_y_3_state = -1LL;  // #3584
                        min_x_3_state = w_2;  // #3585
                        min_y_3_state = h;  // #3586
                    }
                    const bool level0_6 = (bool)(level0_6_state);  // #3587
                    const int64_t max_x_3 = (int64_t)(max_x_3_state);  // #3588
                    const int64_t max_y_3 = (int64_t)(max_y_3_state);  // #3589
                    const int64_t min_x_3 = (int64_t)(min_x_3_state);  // #3590
                    const int64_t min_y_3 = (int64_t)(min_y_3_state);  // #3591
                    const int64_t row = 3LL * ((max_x_3 - min_x_3) + 1LL);  // #1066 #1067 #1068
                    const int64_t rows = (max_y_3 - min_y_3) + 1LL;  // #1069 #1070
                    const int64_t add_134 = row + 7LL;  // #1071
                    const int64_t idiv_25 = add_134 / 8LL;  // #4634
                    const int64_t idiv_26 = add_134 % 8LL;  // #4635
                    const bool idiv_27 = idiv_26 != 0LL;  // #4636
                    const bool idiv_28 = add_134 < 0LL;  // #4637
                    const bool idiv_30 = idiv_28 != false;  // #4639
                    const bool idiv_31 = idiv_27 && idiv_30;  // #4640
                    const int64_t idiv_32 = (idiv_31) ? (1LL) : (0LL);  // #4641
                    const int64_t div_3 = idiv_25 - idiv_32;  // #1072
                    const int64_t pitch = div_3 * 8LL;  // #1073
                    bool choice_20_state = false;  // #3592
                    if (level0_6) {  // #1086
                        const bool cmp_39 = row > 0LL;  // #1074
                        bool choice_19_state = false;  // #3593
                        if (cmp_39) {  // #1083
                            const bool cmp_40 = rows > 0LL;  // #1075
                            bool choice_18_state = false;  // #3594
                            if (cmp_40) {  // #1080
                                choice_18_state = (pitch * rows) <= 4096LL;  // #1076 #1077 #3595
                            } else {
                                choice_18_state = false;  // #3596
                            }
                            choice_19_state = (bool)(choice_18_state);  // #3597 #3598
                        } else {
                            choice_19_state = false;  // #3599
                        }
                        choice_20_state = (bool)(choice_19_state);  // #3600 #3601
                    } else {
                        choice_20_state = false;  // #3602
                    }
                    const bool choice_20 = (bool)(choice_20_state);  // #3603
                    bool done_state = false;  // #3604
                    if (choice_20) {  // #1363
                        const int64_t first_1 = 3LL * ((start + (min_y_3 * w_2)) + min_x_3);  // #1087 #1088 #1089 #1090
                        const int64_t mul_224 = 3LL * w_2;  // #1092
                        const int64_t last = (first_1 + ((rows - 1LL) * mul_224)) + row;  // #1091 #1093 #1094 #1095
                        const GMTensor<float> view_45 = atlas[first_1];  // #1097 #1096
                        gm_to_ub_pad(rect_tile, view_45, rows, row * 4, (mul_224 - row) * 4, 0, true, 0x0ULL);  // #4608 #1099 #4609 #1100
                        PipeBarrier<PIPE_ALL>();  // #1101
                        for (int32_t sample_2 = 0; sample_2 < 4; sample_2 += 1) {  // #3605
                            const Tensor<float, Position::UB> view_46 = tap_values;  // #1102
                            const Tensor<float, Position::UB> view_47 = tap_values[64];  // #1103
                            const Tensor<float, Position::UB> view_48 = rect_coords[((sample_2 * 2) * 64)];  // #1104 #1105
                            PipeBarrier<PIPE_V>();  // c220: V-V hazard #1106 #1107 #1108
                            SetMaskCount();  // #1108
                            SetVectorMask(64);  // #1108
                            vadds(view_46.ptr(), view_48.ptr(), (float)(-((float)(min_x_3))), (uint8_t)(1), (uint16_t)1, (uint16_t)1, (uint16_t)0, (uint16_t)0);  // #1108
                            SetMaskNorm();  // #1108
                            ResetMask();  // #1108
                            const Tensor<float, Position::UB> view_49 = rect_coords[(((sample_2 * 2) + 1) * 64)];  // #1109 #1110 #1111
                            PipeBarrier<PIPE_V>();  // c220: V-V hazard #1112 #1113 #1114
                            SetMaskCount();  // #1114
                            SetVectorMask(64);  // #1114
                            vadds(view_47.ptr(), view_49.ptr(), (float)(-((float)(min_y_3))), (uint8_t)(1), (uint16_t)1, (uint16_t)1, (uint16_t)0, (uint16_t)0);  // #1114
                            SetMaskNorm();  // #1114
                            ResetMask();  // #1114
                            PipeBarrier<PIPE_V>();  // #1115
                            SetMaskCount();  // #1116
                            SetVectorMask(64);  // #1116
                            vmuls(view_46.ptr(), view_46.ptr(), (float)(12.0f), (uint8_t)(1), (uint16_t)1, (uint16_t)1, (uint16_t)0, (uint16_t)0);  // #1116
                            SetMaskNorm();  // #1116
                            ResetMask();  // #1116
                            PipeBarrier<PIPE_V>();  // c220: V-V hazard #1117 #1118 #1119
                            SetMaskCount();  // #1119
                            SetVectorMask(64);  // #1119
                            vmuls(view_47.ptr(), view_47.ptr(), (float)((float)(4LL * pitch)), (uint8_t)(1), (uint16_t)1, (uint16_t)1, (uint16_t)0, (uint16_t)0);  // #1119
                            SetMaskNorm();  // #1119
                            ResetMask();  // #1119
                            PipeBarrier<PIPE_V>();  // #1120
                            SetMaskCount();  // #1121
                            SetVectorMask(64);  // #1121
                            vadd(view_46.ptr(), view_46.ptr(), view_47.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #1121
                            SetMaskNorm();  // #1121
                            ResetMask();  // #1121
                            PipeBarrier<PIPE_V>();  // #1122
                            const Tensor<int32_t, Position::UB> view_50 = rect_offsets.as<int32_t>();  // #1123
                            SetMaskCount();  // #1124
                            SetVectorMask(64);  // #1124
                            vconv_f322s32z(view_50.ptr(), view_46.ptr(), (uint8_t)(1), (uint16_t)1, (uint16_t)1, (uint16_t)8, (uint16_t)8);  // #1124
                            SetMaskNorm();  // #1124
                            ResetMask();  // #1124
                            PipeBarrier<PIPE_V>();  // #1125
                            const int32_t mul_230 = sample_2 * 2;  // #1126
                            const Tensor<float, Position::UB> view_51 = rect_weights[(mul_230 * 64)];  // #1127
                            const Tensor<float, Position::UB> view_52 = rect_weights[((mul_230 + 1) * 64)];  // #1129 #1130
                            PipeBarrier<PIPE_ALL>();  // #1131
                            const Tensor<float, Position::UB> view_53 = tap_weights;  // #1132
                            SetMaskCount();  // #1133
                            SetVectorMask(64);  // #1133
                            vmuls(view_53.ptr(), view_51.ptr(), (float)(-1.0f), (uint8_t)(1), (uint16_t)1, (uint16_t)1, (uint16_t)0, (uint16_t)0);  // #1133
                            SetMaskNorm();  // #1133
                            ResetMask();  // #1133
                            const Tensor<float, Position::UB> view_54 = tap_weights[64];  // #1134
                            PipeBarrier<PIPE_V>();  // c220: V-V hazard #1135
                            SetMaskCount();  // #1135
                            SetVectorMask(64);  // #1135
                            vmuls(view_54.ptr(), view_52.ptr(), (float)(-1.0f), (uint8_t)(1), (uint16_t)1, (uint16_t)1, (uint16_t)0, (uint16_t)0);  // #1135
                            SetMaskNorm();  // #1135
                            ResetMask();  // #1135
                            PipeBarrier<PIPE_V>();  // #1136
                            const Tensor<float, Position::UB> view_55 = tap_weights;  // #1137
                            const Tensor<float, Position::UB> view_56 = tap_weights;  // #1138
                            SetMaskCount();  // #1139
                            SetVectorMask(64);  // #1139
                            vadds(view_55.ptr(), view_56.ptr(), (float)(1.0f), (uint8_t)(1), (uint16_t)1, (uint16_t)1, (uint16_t)0, (uint16_t)0);  // #1139
                            SetMaskNorm();  // #1139
                            ResetMask();  // #1139
                            const Tensor<float, Position::UB> view_57 = tap_weights[64];  // #1140
                            const Tensor<float, Position::UB> view_58 = tap_weights[64];  // #1141
                            PipeBarrier<PIPE_V>();  // c220: V-V hazard #1142
                            SetMaskCount();  // #1142
                            SetVectorMask(64);  // #1142
                            vadds(view_57.ptr(), view_58.ptr(), (float)(1.0f), (uint8_t)(1), (uint16_t)1, (uint16_t)1, (uint16_t)0, (uint16_t)0);  // #1142
                            SetMaskNorm();  // #1142
                            ResetMask();  // #1142
                            PipeBarrier<PIPE_V>();  // #1143
                            const int64_t mul_232 = 4LL * pitch;  // #1144
                            const Tensor<float, Position::UB> view_59 = tap_values;  // #1145
                            const Tensor<uint32_t, Position::UB> view_60 = rect_offsets;  // #1146
                            ResetMask();  // #1147
                            vgather((__ubuf__ uint32_t*)(view_59.ptr()), view_60.ptr(), (uint32_t)((uint64_t)(rect_tile.ptr()) + (uint64_t)(0)), (uint16_t)0, (uint8_t)(1));  // #1147
                            const Tensor<float, Position::UB> view_61 = tap_values[64];  // #1148
                            const Tensor<uint32_t, Position::UB> view_62 = rect_offsets;  // #1149
                            PipeBarrier<PIPE_V>();  // c220: V-V hazard #1150
                            ResetMask();  // #1150
                            vgather((__ubuf__ uint32_t*)(view_61.ptr()), view_62.ptr(), (uint32_t)((uint64_t)(rect_tile.ptr()) + (uint64_t)(12)), (uint16_t)0, (uint8_t)(1));  // #1150
                            const Tensor<float, Position::UB> view_63 = tap_values[128];  // #1153
                            const Tensor<uint32_t, Position::UB> view_64 = rect_offsets;  // #1154
                            PipeBarrier<PIPE_V>();  // c220: V-V hazard #1155
                            ResetMask();  // #1155
                            vgather((__ubuf__ uint32_t*)(view_63.ptr()), view_64.ptr(), (uint32_t)((uint64_t)(rect_tile.ptr()) + (uint64_t)(mul_232)), (uint16_t)0, (uint8_t)(1));  // #1155
                            const int64_t offset_1 = mul_232 + 12LL;  // #1157
                            const Tensor<float, Position::UB> view_65 = tap_values[192];  // #1158
                            const Tensor<uint32_t, Position::UB> view_66 = rect_offsets;  // #1159
                            PipeBarrier<PIPE_V>();  // c220: V-V hazard #1160
                            ResetMask();  // #1160
                            vgather((__ubuf__ uint32_t*)(view_65.ptr()), view_66.ptr(), (uint32_t)((uint64_t)(rect_tile.ptr()) + (uint64_t)(offset_1)), (uint16_t)0, (uint8_t)(1));  // #1160
                            PipeBarrier<PIPE_V>();  // #1161
                            const Tensor<float, Position::UB> view_67 = tap_values;  // #1162
                            const Tensor<float, Position::UB> view_68 = tap_values;  // #1163
                            const Tensor<float, Position::UB> view_69 = tap_weights;  // #1164
                            SetMaskCount();  // #1165
                            SetVectorMask(64);  // #1165
                            vmul(view_67.ptr(), view_68.ptr(), view_69.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #1165
                            SetMaskNorm();  // #1165
                            ResetMask();  // #1165
                            const Tensor<float, Position::UB> view_70 = tap_values[64];  // #1166
                            const Tensor<float, Position::UB> view_71 = tap_values[64];  // #1167
                            PipeBarrier<PIPE_V>();  // c220: V-V hazard #1168
                            SetMaskCount();  // #1168
                            SetVectorMask(64);  // #1168
                            vmul(view_70.ptr(), view_71.ptr(), view_51.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #1168
                            SetMaskNorm();  // #1168
                            ResetMask();  // #1168
                            const Tensor<float, Position::UB> view_72 = tap_values[128];  // #1169
                            const Tensor<float, Position::UB> view_73 = tap_values[128];  // #1170
                            const Tensor<float, Position::UB> view_74 = tap_weights;  // #1171
                            PipeBarrier<PIPE_V>();  // c220: V-V hazard #1172
                            SetMaskCount();  // #1172
                            SetVectorMask(64);  // #1172
                            vmul(view_72.ptr(), view_73.ptr(), view_74.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #1172
                            SetMaskNorm();  // #1172
                            ResetMask();  // #1172
                            const Tensor<float, Position::UB> view_75 = tap_values[192];  // #1173
                            const Tensor<float, Position::UB> view_76 = tap_values[192];  // #1174
                            PipeBarrier<PIPE_V>();  // c220: V-V hazard #1175
                            SetMaskCount();  // #1175
                            SetVectorMask(64);  // #1175
                            vmul(view_75.ptr(), view_76.ptr(), view_51.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #1175
                            SetMaskNorm();  // #1175
                            ResetMask();  // #1175
                            PipeBarrier<PIPE_V>();  // #1176
                            const Tensor<float, Position::UB> view_77 = tap_values;  // #1177
                            const Tensor<float, Position::UB> view_78 = tap_values;  // #1178
                            const Tensor<float, Position::UB> view_79 = tap_values[64];  // #1179
                            SetMaskCount();  // #1180
                            SetVectorMask(64);  // #1180
                            vadd(view_77.ptr(), view_78.ptr(), view_79.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #1180
                            SetMaskNorm();  // #1180
                            ResetMask();  // #1180
                            const Tensor<float, Position::UB> view_80 = tap_values[128];  // #1181
                            const Tensor<float, Position::UB> view_81 = tap_values[128];  // #1182
                            const Tensor<float, Position::UB> view_82 = tap_values[192];  // #1183
                            PipeBarrier<PIPE_V>();  // c220: V-V hazard #1184
                            SetMaskCount();  // #1184
                            SetVectorMask(64);  // #1184
                            vadd(view_80.ptr(), view_81.ptr(), view_82.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #1184
                            SetMaskNorm();  // #1184
                            ResetMask();  // #1184
                            PipeBarrier<PIPE_V>();  // #1185
                            const Tensor<float, Position::UB> view_83 = tap_values;  // #1186
                            const Tensor<float, Position::UB> view_84 = tap_values;  // #1187
                            const Tensor<float, Position::UB> view_85 = tap_weights[64];  // #1188
                            SetMaskCount();  // #1189
                            SetVectorMask(64);  // #1189
                            vmul(view_83.ptr(), view_84.ptr(), view_85.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #1189
                            SetMaskNorm();  // #1189
                            ResetMask();  // #1189
                            const Tensor<float, Position::UB> view_86 = tap_values[128];  // #1190
                            const Tensor<float, Position::UB> view_87 = tap_values[128];  // #1191
                            PipeBarrier<PIPE_V>();  // c220: V-V hazard #1192
                            SetMaskCount();  // #1192
                            SetVectorMask(64);  // #1192
                            vmul(view_86.ptr(), view_87.ptr(), view_52.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #1192
                            SetMaskNorm();  // #1192
                            ResetMask();  // #1192
                            PipeBarrier<PIPE_V>();  // #1193
                            const Tensor<float, Position::UB> view_88 = tap_values;  // #1194
                            const Tensor<float, Position::UB> view_89 = tap_values;  // #1195
                            const Tensor<float, Position::UB> view_90 = tap_values[128];  // #1196
                            SetMaskCount();  // #1197
                            SetVectorMask(64);  // #1197
                            vadd(view_88.ptr(), view_89.ptr(), view_90.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #1197
                            SetMaskNorm();  // #1197
                            ResetMask();  // #1197
                            PipeBarrier<PIPE_V>();  // #1198
                            const Tensor<float, Position::UB> view_91 = colors;  // #1199
                            const Tensor<float, Position::UB> view_92 = colors;  // #1200
                            const Tensor<float, Position::UB> view_93 = tap_values;  // #1201
                            SetMaskCount();  // #1202
                            SetVectorMask(64);  // #1202
                            vadd(view_91.ptr(), view_92.ptr(), view_93.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #1202
                            SetMaskNorm();  // #1202
                            ResetMask();  // #1202
                            PipeBarrier<PIPE_V>();  // #1203
                            const int64_t mul_233 = 4LL * pitch;  // #1204
                            const Tensor<float, Position::UB> view_94 = tap_values;  // #1205
                            const Tensor<uint32_t, Position::UB> view_95 = rect_offsets;  // #1206
                            ResetMask();  // #1207
                            vgather((__ubuf__ uint32_t*)(view_94.ptr()), view_95.ptr(), (uint32_t)((uint64_t)(rect_tile.ptr()) + (uint64_t)(4)), (uint16_t)0, (uint8_t)(1));  // #1207
                            const Tensor<float, Position::UB> view_96 = tap_values[64];  // #1208
                            const Tensor<uint32_t, Position::UB> view_97 = rect_offsets;  // #1209
                            PipeBarrier<PIPE_V>();  // c220: V-V hazard #1210
                            ResetMask();  // #1210
                            vgather((__ubuf__ uint32_t*)(view_96.ptr()), view_97.ptr(), (uint32_t)((uint64_t)(rect_tile.ptr()) + (uint64_t)(16)), (uint16_t)0, (uint8_t)(1));  // #1210
                            const Tensor<float, Position::UB> view_98 = tap_values[128];  // #1213
                            const Tensor<uint32_t, Position::UB> view_99 = rect_offsets;  // #1214
                            PipeBarrier<PIPE_V>();  // c220: V-V hazard #1211 #1215
                            ResetMask();  // #1215
                            vgather((__ubuf__ uint32_t*)(view_98.ptr()), view_99.ptr(), (uint32_t)((uint64_t)(rect_tile.ptr()) + (uint64_t)(4LL + mul_233)), (uint16_t)0, (uint8_t)(1));  // #1215
                            const int64_t offset_3 = (4LL + mul_233) + 12LL;  // #1216 #1217
                            const Tensor<float, Position::UB> view_100 = tap_values[192];  // #1218
                            const Tensor<uint32_t, Position::UB> view_101 = rect_offsets;  // #1219
                            PipeBarrier<PIPE_V>();  // c220: V-V hazard #1220
                            ResetMask();  // #1220
                            vgather((__ubuf__ uint32_t*)(view_100.ptr()), view_101.ptr(), (uint32_t)((uint64_t)(rect_tile.ptr()) + (uint64_t)(offset_3)), (uint16_t)0, (uint8_t)(1));  // #1220
                            PipeBarrier<PIPE_V>();  // #1221
                            const Tensor<float, Position::UB> view_102 = tap_values;  // #1222
                            const Tensor<float, Position::UB> view_103 = tap_values;  // #1223
                            const Tensor<float, Position::UB> view_104 = tap_weights;  // #1224
                            SetMaskCount();  // #1225
                            SetVectorMask(64);  // #1225
                            vmul(view_102.ptr(), view_103.ptr(), view_104.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #1225
                            SetMaskNorm();  // #1225
                            ResetMask();  // #1225
                            const Tensor<float, Position::UB> view_105 = tap_values[64];  // #1226
                            const Tensor<float, Position::UB> view_106 = tap_values[64];  // #1227
                            PipeBarrier<PIPE_V>();  // c220: V-V hazard #1228
                            SetMaskCount();  // #1228
                            SetVectorMask(64);  // #1228
                            vmul(view_105.ptr(), view_106.ptr(), view_51.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #1228
                            SetMaskNorm();  // #1228
                            ResetMask();  // #1228
                            const Tensor<float, Position::UB> view_107 = tap_values[128];  // #1229
                            const Tensor<float, Position::UB> view_108 = tap_values[128];  // #1230
                            const Tensor<float, Position::UB> view_109 = tap_weights;  // #1231
                            PipeBarrier<PIPE_V>();  // c220: V-V hazard #1232
                            SetMaskCount();  // #1232
                            SetVectorMask(64);  // #1232
                            vmul(view_107.ptr(), view_108.ptr(), view_109.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #1232
                            SetMaskNorm();  // #1232
                            ResetMask();  // #1232
                            const Tensor<float, Position::UB> view_npub = tap_values[192];  // #1233
                            const Tensor<float, Position::UB> view_111 = tap_values[192];  // #1234
                            PipeBarrier<PIPE_V>();  // c220: V-V hazard #1235
                            SetMaskCount();  // #1235
                            SetVectorMask(64);  // #1235
                            vmul(view_npub.ptr(), view_111.ptr(), view_51.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #1235
                            SetMaskNorm();  // #1235
                            ResetMask();  // #1235
                            PipeBarrier<PIPE_V>();  // #1236
                            const Tensor<float, Position::UB> view_112 = tap_values;  // #1237
                            const Tensor<float, Position::UB> view_113 = tap_values;  // #1238
                            const Tensor<float, Position::UB> view_114 = tap_values[64];  // #1239
                            SetMaskCount();  // #1240
                            SetVectorMask(64);  // #1240
                            vadd(view_112.ptr(), view_113.ptr(), view_114.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #1240
                            SetMaskNorm();  // #1240
                            ResetMask();  // #1240
                            const Tensor<float, Position::UB> view_115 = tap_values[128];  // #1241
                            const Tensor<float, Position::UB> view_116 = tap_values[128];  // #1242
                            const Tensor<float, Position::UB> view_117 = tap_values[192];  // #1243
                            PipeBarrier<PIPE_V>();  // c220: V-V hazard #1244
                            SetMaskCount();  // #1244
                            SetVectorMask(64);  // #1244
                            vadd(view_115.ptr(), view_116.ptr(), view_117.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #1244
                            SetMaskNorm();  // #1244
                            ResetMask();  // #1244
                            PipeBarrier<PIPE_V>();  // #1245
                            const Tensor<float, Position::UB> view_118 = tap_values;  // #1246
                            const Tensor<float, Position::UB> view_119 = tap_values;  // #1247
                            const Tensor<float, Position::UB> view_120 = tap_weights[64];  // #1248
                            SetMaskCount();  // #1249
                            SetVectorMask(64);  // #1249
                            vmul(view_118.ptr(), view_119.ptr(), view_120.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #1249
                            SetMaskNorm();  // #1249
                            ResetMask();  // #1249
                            const Tensor<float, Position::UB> view_121 = tap_values[128];  // #1250
                            const Tensor<float, Position::UB> view_122 = tap_values[128];  // #1251
                            PipeBarrier<PIPE_V>();  // c220: V-V hazard #1252
                            SetMaskCount();  // #1252
                            SetVectorMask(64);  // #1252
                            vmul(view_121.ptr(), view_122.ptr(), view_52.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #1252
                            SetMaskNorm();  // #1252
                            ResetMask();  // #1252
                            PipeBarrier<PIPE_V>();  // #1253
                            const Tensor<float, Position::UB> view_123 = tap_values;  // #1254
                            const Tensor<float, Position::UB> view_124 = tap_values;  // #1255
                            const Tensor<float, Position::UB> view_125 = tap_values[128];  // #1256
                            SetMaskCount();  // #1257
                            SetVectorMask(64);  // #1257
                            vadd(view_123.ptr(), view_124.ptr(), view_125.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #1257
                            SetMaskNorm();  // #1257
                            ResetMask();  // #1257
                            PipeBarrier<PIPE_V>();  // #1258
                            const Tensor<float, Position::UB> view_126 = colors[64];  // #1259
                            const Tensor<float, Position::UB> view_127 = colors[64];  // #1260
                            const Tensor<float, Position::UB> view_128 = tap_values;  // #1261
                            SetMaskCount();  // #1262
                            SetVectorMask(64);  // #1262
                            vadd(view_126.ptr(), view_127.ptr(), view_128.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #1262
                            SetMaskNorm();  // #1262
                            ResetMask();  // #1262
                            PipeBarrier<PIPE_V>();  // #1263
                            const int64_t mul_234 = 4LL * pitch;  // #1264
                            const Tensor<float, Position::UB> view_129 = tap_values;  // #1265
                            const Tensor<uint32_t, Position::UB> view_130 = rect_offsets;  // #1266
                            ResetMask();  // #1267
                            vgather((__ubuf__ uint32_t*)(view_129.ptr()), view_130.ptr(), (uint32_t)((uint64_t)(rect_tile.ptr()) + (uint64_t)(8)), (uint16_t)0, (uint8_t)(1));  // #1267
                            const Tensor<float, Position::UB> view_131 = tap_values[64];  // #1268
                            const Tensor<uint32_t, Position::UB> view_132 = rect_offsets;  // #1269
                            PipeBarrier<PIPE_V>();  // c220: V-V hazard #1270
                            ResetMask();  // #1270
                            vgather((__ubuf__ uint32_t*)(view_131.ptr()), view_132.ptr(), (uint32_t)((uint64_t)(rect_tile.ptr()) + (uint64_t)(20)), (uint16_t)0, (uint8_t)(1));  // #1270
                            const Tensor<float, Position::UB> view_133 = tap_values[128];  // #1273
                            const Tensor<uint32_t, Position::UB> view_134 = rect_offsets;  // #1274
                            PipeBarrier<PIPE_V>();  // c220: V-V hazard #1271 #1275
                            ResetMask();  // #1275
                            vgather((__ubuf__ uint32_t*)(view_133.ptr()), view_134.ptr(), (uint32_t)((uint64_t)(rect_tile.ptr()) + (uint64_t)(8LL + mul_234)), (uint16_t)0, (uint8_t)(1));  // #1275
                            const int64_t offset_5 = (8LL + mul_234) + 12LL;  // #1276 #1277
                            const Tensor<float, Position::UB> view_135 = tap_values[192];  // #1278
                            const Tensor<uint32_t, Position::UB> view_136 = rect_offsets;  // #1279
                            PipeBarrier<PIPE_V>();  // c220: V-V hazard #1280
                            ResetMask();  // #1280
                            vgather((__ubuf__ uint32_t*)(view_135.ptr()), view_136.ptr(), (uint32_t)((uint64_t)(rect_tile.ptr()) + (uint64_t)(offset_5)), (uint16_t)0, (uint8_t)(1));  // #1280
                            PipeBarrier<PIPE_V>();  // #1281
                            const Tensor<float, Position::UB> view_137 = tap_values;  // #1282
                            const Tensor<float, Position::UB> view_138 = tap_values;  // #1283
                            const Tensor<float, Position::UB> view_139 = tap_weights;  // #1284
                            SetMaskCount();  // #1285
                            SetVectorMask(64);  // #1285
                            vmul(view_137.ptr(), view_138.ptr(), view_139.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #1285
                            SetMaskNorm();  // #1285
                            ResetMask();  // #1285
                            const Tensor<float, Position::UB> view_140 = tap_values[64];  // #1286
                            const Tensor<float, Position::UB> view_141 = tap_values[64];  // #1287
                            PipeBarrier<PIPE_V>();  // c220: V-V hazard #1288
                            SetMaskCount();  // #1288
                            SetVectorMask(64);  // #1288
                            vmul(view_140.ptr(), view_141.ptr(), view_51.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #1288
                            SetMaskNorm();  // #1288
                            ResetMask();  // #1288
                            const Tensor<float, Position::UB> view_142 = tap_values[128];  // #1289
                            const Tensor<float, Position::UB> view_143 = tap_values[128];  // #1290
                            const Tensor<float, Position::UB> view_144 = tap_weights;  // #1291
                            PipeBarrier<PIPE_V>();  // c220: V-V hazard #1292
                            SetMaskCount();  // #1292
                            SetVectorMask(64);  // #1292
                            vmul(view_142.ptr(), view_143.ptr(), view_144.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #1292
                            SetMaskNorm();  // #1292
                            ResetMask();  // #1292
                            const Tensor<float, Position::UB> view_145 = tap_values[192];  // #1293
                            const Tensor<float, Position::UB> view_146 = tap_values[192];  // #1294
                            PipeBarrier<PIPE_V>();  // c220: V-V hazard #1295
                            SetMaskCount();  // #1295
                            SetVectorMask(64);  // #1295
                            vmul(view_145.ptr(), view_146.ptr(), view_51.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #1295
                            SetMaskNorm();  // #1295
                            ResetMask();  // #1295
                            PipeBarrier<PIPE_V>();  // #1296
                            const Tensor<float, Position::UB> view_147 = tap_values;  // #1297
                            const Tensor<float, Position::UB> view_148 = tap_values;  // #1298
                            const Tensor<float, Position::UB> view_149 = tap_values[64];  // #1299
                            SetMaskCount();  // #1300
                            SetVectorMask(64);  // #1300
                            vadd(view_147.ptr(), view_148.ptr(), view_149.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #1300
                            SetMaskNorm();  // #1300
                            ResetMask();  // #1300
                            const Tensor<float, Position::UB> view_150 = tap_values[128];  // #1301
                            const Tensor<float, Position::UB> view_151 = tap_values[128];  // #1302
                            const Tensor<float, Position::UB> view_152 = tap_values[192];  // #1303
                            PipeBarrier<PIPE_V>();  // c220: V-V hazard #1304
                            SetMaskCount();  // #1304
                            SetVectorMask(64);  // #1304
                            vadd(view_150.ptr(), view_151.ptr(), view_152.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #1304
                            SetMaskNorm();  // #1304
                            ResetMask();  // #1304
                            PipeBarrier<PIPE_V>();  // #1305
                            const Tensor<float, Position::UB> view_153 = tap_values;  // #1306
                            const Tensor<float, Position::UB> view_154 = tap_values;  // #1307
                            const Tensor<float, Position::UB> view_155 = tap_weights[64];  // #1308
                            SetMaskCount();  // #1309
                            SetVectorMask(64);  // #1309
                            vmul(view_153.ptr(), view_154.ptr(), view_155.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #1309
                            SetMaskNorm();  // #1309
                            ResetMask();  // #1309
                            const Tensor<float, Position::UB> view_156 = tap_values[128];  // #1310
                            const Tensor<float, Position::UB> view_157 = tap_values[128];  // #1311
                            PipeBarrier<PIPE_V>();  // c220: V-V hazard #1312
                            SetMaskCount();  // #1312
                            SetVectorMask(64);  // #1312
                            vmul(view_156.ptr(), view_157.ptr(), view_52.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #1312
                            SetMaskNorm();  // #1312
                            ResetMask();  // #1312
                            PipeBarrier<PIPE_V>();  // #1313
                            const Tensor<float, Position::UB> view_158 = tap_values;  // #1314
                            const Tensor<float, Position::UB> view_159 = tap_values;  // #1315
                            const Tensor<float, Position::UB> view_160 = tap_values[128];  // #1316
                            SetMaskCount();  // #1317
                            SetVectorMask(64);  // #1317
                            vadd(view_158.ptr(), view_159.ptr(), view_160.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #1317
                            SetMaskNorm();  // #1317
                            ResetMask();  // #1317
                            PipeBarrier<PIPE_V>();  // #1318
                            const Tensor<float, Position::UB> view_161 = colors[128];  // #1319
                            const Tensor<float, Position::UB> view_162 = colors[128];  // #1320
                            const Tensor<float, Position::UB> view_163 = tap_values;  // #1321
                            SetMaskCount();  // #1322
                            SetVectorMask(64);  // #1322
                            vadd(view_161.ptr(), view_162.ptr(), view_163.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #1322
                            SetMaskNorm();  // #1322
                            ResetMask();  // #1322
                            PipeBarrier<PIPE_V>();  // #1323
                            PipeBarrier<PIPE_ALL>();  // #1324
                        }
                        const float emission_4 = attributes.load((uniform_3 * 13) + 3);  // #1328 #1329 #1330
                        const Tensor<float, Position::UB> view_164 = colors;  // #1331
                        const Tensor<float, Position::UB> view_165 = colors;  // #1332
                        PipeBarrier<PIPE_V>();  // c220: V-V hazard #1333
                        SetMaskCount();  // #1333
                        SetVectorMask(64);  // #1333
                        vmuls(view_164.ptr(), view_165.ptr(), (float)(0.25f), (uint8_t)(1), (uint16_t)1, (uint16_t)1, (uint16_t)0, (uint16_t)0);  // #1333
                        SetMaskNorm();  // #1333
                        ResetMask();  // #1333
                        PipeBarrier<PIPE_V>();  // #1334
                        const Tensor<float, Position::UB> view_166 = colors;  // #1335
                        const Tensor<float, Position::UB> view_167 = colors;  // #1336
                        SetMaskCount();  // #1337
                        SetVectorMask(64);  // #1337
                        vadds(view_166.ptr(), view_167.ptr(), (float)(emission_4), (uint8_t)(1), (uint16_t)1, (uint16_t)1, (uint16_t)0, (uint16_t)0);  // #1337
                        SetMaskNorm();  // #1337
                        ResetMask();  // #1337
                        const float emission_5 = attributes.load((uniform_3 * 13) + 4);  // #1339 #1340 #1341
                        const Tensor<float, Position::UB> view_npuc = colors[64];  // #1342
                        const Tensor<float, Position::UB> view_169 = colors[64];  // #1343
                        PipeBarrier<PIPE_V>();  // c220: V-V hazard #1344
                        SetMaskCount();  // #1344
                        SetVectorMask(64);  // #1344
                        vmuls(view_npuc.ptr(), view_169.ptr(), (float)(0.25f), (uint8_t)(1), (uint16_t)1, (uint16_t)1, (uint16_t)0, (uint16_t)0);  // #1344
                        SetMaskNorm();  // #1344
                        ResetMask();  // #1344
                        PipeBarrier<PIPE_V>();  // #1345
                        const Tensor<float, Position::UB> view_170 = colors[64];  // #1346
                        const Tensor<float, Position::UB> view_171 = colors[64];  // #1347
                        SetMaskCount();  // #1348
                        SetVectorMask(64);  // #1348
                        vadds(view_170.ptr(), view_171.ptr(), (float)(emission_5), (uint8_t)(1), (uint16_t)1, (uint16_t)1, (uint16_t)0, (uint16_t)0);  // #1348
                        SetMaskNorm();  // #1348
                        ResetMask();  // #1348
                        const float emission_6 = attributes.load((uniform_3 * 13) + 5);  // #1350 #1351 #1352
                        const Tensor<float, Position::UB> view_172 = colors[128];  // #1353
                        const Tensor<float, Position::UB> view_173 = colors[128];  // #1354
                        PipeBarrier<PIPE_V>();  // c220: V-V hazard #1355
                        SetMaskCount();  // #1355
                        SetVectorMask(64);  // #1355
                        vmuls(view_172.ptr(), view_173.ptr(), (float)(0.25f), (uint8_t)(1), (uint16_t)1, (uint16_t)1, (uint16_t)0, (uint16_t)0);  // #1355
                        SetMaskNorm();  // #1355
                        ResetMask();  // #1355
                        PipeBarrier<PIPE_V>();  // #1356
                        const Tensor<float, Position::UB> view_174 = colors[128];  // #1357
                        const Tensor<float, Position::UB> view_175 = colors[128];  // #1358
                        SetMaskCount();  // #1359
                        SetVectorMask(64);  // #1359
                        vadds(view_174.ptr(), view_175.ptr(), (float)(emission_6), (uint8_t)(1), (uint16_t)1, (uint16_t)1, (uint16_t)0, (uint16_t)0);  // #1359
                        SetMaskNorm();  // #1359
                        ResetMask();  // #1359
                        PipeBarrier<PIPE_ALL>();  // #1360
                        done_state = true;  // #3606
                    } else {
                        done_state = false;  // #3607
                    }
                    done_1_state = (bool)(done_state);  // #3608 #3609
                } else {
                    done_1_state = false;  // #3610
                }
                sampled_state = (bool)(done_1_state);  // #3611 #3612
            } else {
                sampled_state = false;  // #3613
            }
            sampled_1_state = (bool)(sampled_state);  // #3614 #3615
        } else {
            sampled_1_state = solid_3;  // #3616
        }
        const bool sampled_1 = (bool)(sampled_1_state);  // #3617
        const bool not_6 = !(sampled_1);  // #1373
        int32_t invalid_texture_4_state = 0;  // #3618
        if (not_6) {  // #3266
            int32_t invalid_texture_3_state = 0;  // #3619
            for (int32_t lane_2 = 0; lane_2 < valid; lane_2 += 1) {  // #4600
                const int32_t invalid_texture_carry = (int32_t)(invalid_texture_3_state);  // #3620
                const int32_t tid_1 = ids.load(lane_2);  // #1375
                const bool cmp_42 = tid_1 >= 0;  // #1376
                bool choice_21_state = false;  // #3621
                if (cmp_42) {  // #1380
                    choice_21_state = tid_1 < triangle_count;  // #1377 #3622
                } else {
                    choice_21_state = false;  // #3623
                }
                const bool choice_21 = (bool)(choice_21_state);  // #3624
                int32_t invalid_texture_2_state = 0;  // #3625
                if (choice_21) {  // #3261
                    const float red = attributes.load(tid_1 * 13);  // #1382 #1383
                    const float green = attributes.load((tid_1 * 13) + 1);  // #1385 #1386 #1387
                    const float blue = attributes.load((tid_1 * 13) + 2);  // #1389 #1390 #1391
                    const float re = attributes.load((tid_1 * 13) + 3);  // #1393 #1394 #1395
                    const float ge = attributes.load((tid_1 * 13) + 4);  // #1397 #1398 #1399
                    const float be = attributes.load((tid_1 * 13) + 5);  // #1401 #1402 #1403
                    const int32_t slot_3 = tex_ids.load(tid_1 * 2);  // #1406 #1407
                    const bool cmp_44 = slot_3 >= 0;  // #1408
                    float blue_15_state = 0.0f;  // #3626
                    int32_t error_13_state = 0;  // #3627
                    float green_15_state = 0.0f;  // #3628
                    float red_15_state = 0.0f;  // #3629
                    if (cmp_44) {  // #2324
                        const float lod = rho.load(lane_2) / 0.6931471805599453f;  // #1410 #1411
                        const int32_t index_1 = slot_3 * mip_stride;  // #1412
                        const int64_t last_1 = level_counts.load(slot_3) - 1LL;  // #1414 #1415
                        const float level = min((float)(max((float)(lod), (float)(0.0f))), (float)((float)(last_1)));  // #1416 #1417 #1418
                        const int64_t low = (int64_t)(level);  // #1419
                        const int64_t high = Min(low + 1LL, last_1);  // #1420 #1421
                        const float weight = level - (float)(low);  // #1422 #1423
                        const int64_t lo = index_1 + low;  // #1424
                        const int64_t hi = index_1 + high;  // #1425
                        const int64_t lo_width = mip_widths.load(lo);  // #1427
                        const int64_t lo_height = mip_heights.load(lo);  // #1429
                        const int64_t lo_offset = mip_offsets.load(lo);  // #1431
                        const int64_t hi_width = mip_widths.load(hi);  // #1433
                        const int64_t hi_height = mip_heights.load(hi);  // #1435
                        const int64_t hi_offset = mip_offsets.load(hi);  // #1437
                        const float r = (float)(0.0f);  // #1438
                        const float g = (float)(0.0f);  // #1439
                        const float b_17 = (float)(0.0f);  // #1440
                        float b_19_state = b_17;  // #3630
                        int32_t error_11_state = 0;  // #3631
                        float g_2_state = g;  // #3632
                        float r_2_state = r;  // #3633
                        for (int32_t sample_3 = 0; sample_3 < samples; sample_3 += 1) {  // #workstation
                            const float b_carry = (float)(b_19_state);  // #3634
                            const int32_t error_carry = (int32_t)(error_11_state);  // #3635
                            const float g_carry = (float)(g_2_state);  // #3636
                            const float r_carry = (float)(r_2_state);  // #3637
                            const float load_57 = coordinates.load((sample_3 * 128) + lane_2);  // #1444 #1445 #1446 #1442
                            const float residual = load_57 - load_57;  // #1447
                            const bool cmp_45 = load_57 > -8388608.0f;  // #1448
                            bool choice_22_state = false;  // #3638
                            if (cmp_45) {  // #1452
                                choice_22_state = load_57 < 8388608.0f;  // #1449 #3639
                            } else {
                                choice_22_state = false;  // #3640
                            }
                            const bool choice_22 = (bool)(choice_22_state);  // #3641
                            float u_2_state = 0.0f;  // #3642
                            if (choice_22) {  // #1464
                                const int32_t i = (int32_t)(load_57);  // #1453
                                const bool cmp_47 = (float)(i) > load_57;  // #1454 #1455
                                int32_t i_2_state = 0;  // #3643
                                if (cmp_47) {  // #1459
                                    i_2_state = i - 1;  // #1456 #3644
                                } else {
                                    i_2_state = i;  // #3645
                                }
                                const int32_t i_2 = (int32_t)(i_2_state);  // #3646
                                u_2_state = load_57 - (float)(i_2);  // #1460 #1461 #3647
                            } else {
                                u_2_state = residual;  // #3648
                            }
                            const float u_2 = (float)(u_2_state);  // #3649
                            const int32_t add_156 = (sample_3 * 2) + 1;  // #1465 #1466
                            const float load_58 = coordinates.load((add_156 * 64) + lane_2);  // #1468 #1469 #1470
                            const float residual_2 = load_58 - load_58;  // #1471
                            const bool cmp_48 = load_58 > -8388608.0f;  // #1472
                            bool choice_23_state = false;  // #3650
                            if (cmp_48) {  // #1476
                                choice_23_state = load_58 < 8388608.0f;  // #1473 #3651
                            } else {
                                choice_23_state = false;  // #3652
                            }
                            const bool choice_23 = (bool)(choice_23_state);  // #3653
                            float v_2_state = 0.0f;  // #3654
                            if (choice_23) {  // #1488
                                const int32_t i_3 = (int32_t)(load_58);  // #1477
                                const bool cmp_50 = (float)(i_3) > load_58;  // #1478 #1479
                                int32_t i_5_state = 0;  // #3655
                                if (cmp_50) {  // #1483
                                    i_5_state = i_3 - 1;  // #1480 #3656
                                } else {
                                    i_5_state = i_3;  // #3657
                                }
                                const int32_t i_5 = (int32_t)(i_5_state);  // #3658
                                v_2_state = load_58 - (float)(i_5);  // #1484 #1485 #3659
                            } else {
                                v_2_state = residual_2;  // #3660
                            }
                            const float v_2 = (float)(v_2_state);  // #3661
                            const float cast_27 = (float)(0.0f);  // #1489
                            const float cast_28 = (float)(0.0f);  // #1490
                            const float cast_29 = (float)(0.0f);  // #1491
                            const bool cmp_51 = lo_width > 0LL;  // #1493
                            bool choice_29_state = false;  // #3662
                            if (cmp_51) {  // #1519
                                const bool cmp_52 = lo_height > 0LL;  // #1494
                                bool choice_28_state = false;  // #3663
                                if (cmp_52) {  // #1516
                                    const bool cmp_53 = lo_width < 8388608LL;  // #1495
                                    bool choice_27_state = false;  // #3664
                                    if (cmp_53) {  // #1513
                                        const bool cmp_54 = lo_height < 8388608LL;  // #1496
                                        bool choice_26_state = false;  // #3665
                                        if (cmp_54) {  // #1510
                                            const bool cmp_55 = lo_offset >= 0LL;  // #1497
                                            bool choice_25_state = false;  // #3666
                                            if (cmp_55) {  // #1507
                                                const bool cmp_56 = (lo_offset + (lo_width * lo_height)) <= texels;  // #1498 #1499 #1500
                                                bool choice_24_state = false;  // #3667
                                                if (cmp_56) {  // #1504
                                                    choice_24_state = texels <= 715827882LL;  // #1501 #3668
                                                } else {
                                                    choice_24_state = false;  // #3669
                                                }
                                                choice_25_state = (bool)(choice_24_state);  // #3670 #3671
                                            } else {
                                                choice_25_state = false;  // #3672
                                            }
                                            choice_26_state = (bool)(choice_25_state);  // #3673 #3674
                                        } else {
                                            choice_26_state = false;  // #3675
                                        }
                                        choice_27_state = (bool)(choice_26_state);  // #3676 #3677
                                    } else {
                                        choice_27_state = false;  // #3678
                                    }
                                    choice_28_state = (bool)(choice_27_state);  // #3679 #3680
                                } else {
                                    choice_28_state = false;  // #3681
                                }
                                choice_29_state = (bool)(choice_28_state);  // #3682 #3683
                            } else {
                                choice_29_state = false;  // #3684
                            }
                            const bool choice_29 = (bool)(choice_29_state);  // #3685
                            float blue_7_state = 0.0f;  // #3686
                            int32_t error_4_state = 0;  // #3687
                            float green_7_state = 0.0f;  // #3688
                            float red_7_state = 0.0f;  // #3689
                            if (choice_29) {  // #1889
                                const bool cmp_58 = u_2 >= 0.0f;  // #1520
                                bool choice_32_state = false;  // #3690
                                if (cmp_58) {  // #1532
                                    const bool cmp_59 = u_2 <= 1.0f;  // #1521
                                    bool choice_31_state = false;  // #3691
                                    if (cmp_59) {  // #1529
                                        const bool cmp_60 = v_2 >= 0.0f;  // #1522
                                        bool choice_30_state = false;  // #3692
                                        if (cmp_60) {  // #1526
                                            choice_30_state = v_2 <= 1.0f;  // #1523 #3693
                                        } else {
                                            choice_30_state = false;  // #3694
                                        }
                                        choice_31_state = (bool)(choice_30_state);  // #3695 #3696
                                    } else {
                                        choice_31_state = false;  // #3697
                                    }
                                    choice_32_state = (bool)(choice_31_state);  // #3698 #3699
                                } else {
                                    choice_32_state = false;  // #3700
                                }
                                const bool choice_32 = (bool)(choice_32_state);  // #3701
                                float blue_2_state = 0.0f;  // #3702
                                int32_t error_3_state = 0;  // #3703
                                float green_2_state = 0.0f;  // #3704
                                float red_2_state = 0.0f;  // #3705
                                if (choice_32) {  // #1663
                                    const int32_t w_3 = (int32_t)(lo_width);  // #1533
                                    const int32_t h_1 = (int32_t)(lo_height);  // #1534
                                    const float x = (u_2 * (float)(w_3)) - 0.5f;  // #1535 #1536 #1537
                                    const float y = (v_2 * (float)(h_1)) - 0.5f;  // #1538 #1539 #1540
                                    const bool cmp_62 = x >= 0.0f;  // #1541
                                    int32_t x0_state = 0;  // #3706
                                    if (cmp_62) {  // #1545
                                        x0_state = (int32_t)(x);  // #1542 #3707
                                    } else {
                                        x0_state = -1;  // #3708
                                    }
                                    const int32_t x0 = (int32_t)(x0_state);  // #3709
                                    const bool cmp_63 = y >= 0.0f;  // #1546
                                    int32_t y0_state = 0;  // #3710
                                    if (cmp_63) {  // #1550
                                        y0_state = (int32_t)(y);  // #1547 #3711
                                    } else {
                                        y0_state = -1;  // #3712
                                    }
                                    const int32_t y0_ = (int32_t)(y0_state);  // #3713
                                    const int32_t x1 = x0 + 1;  // #1551
                                    const int32_t y1_ = y0_ + 1;  // #1552
                                    const float ax = x - (float)(x0);  // #1553 #1554
                                    const float ay = y - (float)(y0_);  // #1555 #1556
                                    const bool cmp_64 = x0 >= 0;  // #1557
                                    int32_t lx_state = 0;  // #3714
                                    if (cmp_64) {  // #1561
                                        lx_state = x0;  // #3715
                                    } else {
                                        lx_state = w_3 - 1;  // #1558 #3716
                                    }
                                    const int32_t lx = (int32_t)(lx_state);  // #3717
                                    const bool cmp_65 = x1 < w_3;  // #1562
                                    int32_t rx_1_state = 0;  // #3718
                                    if (cmp_65) {  // #1565
                                        rx_1_state = x1;  // #3719
                                    } else {
                                        rx_1_state = 0;  // #3720
                                    }
                                    const int32_t rx_1 = (int32_t)(rx_1_state);  // #3721
                                    const bool cmp_66 = y0_ >= 0;  // #1566
                                    int32_t ly_state = 0;  // #3722
                                    if (cmp_66) {  // #1570
                                        ly_state = y0_;  // #3723
                                    } else {
                                        ly_state = h_1 - 1;  // #1567 #3724
                                    }
                                    const int32_t ly = (int32_t)(ly_state);  // #3725
                                    const bool cmp_67 = y1_ < h_1;  // #1571
                                    int32_t ry_1_state = 0;  // #3726
                                    if (cmp_67) {  // #1574
                                        ry_1_state = y1_;  // #3727
                                    } else {
                                        ry_1_state = 0;  // #3728
                                    }
                                    const int32_t ry_1 = (int32_t)(ry_1_state);  // #3729
                                    const int32_t cast_36 = (int32_t)(lo_offset);  // #1575
                                    const int32_t row0 = cast_36 + (ly * w_3);  // #1576 #1577
                                    const int32_t row1 = cast_36 + (ry_1 * w_3);  // #1579 #1580
                                    const int32_t i00 = 3 * (row0 + lx);  // #1581 #1582
                                    const int32_t i01 = 3 * (row0 + rx_1);  // #1583 #1584
                                    const int32_t i10 = 3 * (row1 + lx);  // #1585 #1586
                                    const int32_t i11 = 3 * (row1 + rx_1);  // #1587 #1588
                                    const float p00 = atlas.load(i00);  // #1591
                                    const float p01 = atlas.load(i01);  // #1594
                                    const float p10 = atlas.load(i10);  // #1597
                                    const float p11 = atlas.load(i11);  // #1600
                                    const float red_1 = (((p00 * (1.0f - ax)) + (p01 * ax)) * (1.0f - ay)) + (((p10 * (1.0f - ax)) + (p11 * ax)) * ay);  // #1601 #1602 #1603 #1604 #1605 #1606 #1607 #1608 #1609 #1610 #1611 #1612
                                    const float p00_1 = atlas.load(i00 + 1);  // #1613 #1615
                                    const float p01_1 = atlas.load(i01 + 1);  // #1616 #1618
                                    const float p10_1 = atlas.load(i10 + 1);  // #1619 #1621
                                    const float p11_1 = atlas.load(i11 + 1);  // #1622 #1624
                                    const float green_1 = (((p00_1 * (1.0f - ax)) + (p01_1 * ax)) * (1.0f - ay)) + (((p10_1 * (1.0f - ax)) + (p11_1 * ax)) * ay);  // #1625 #1626 #1627 #1628 #1629 #1630 #1631 #1632 #1633 #1634 #1635 #1636
                                    const float p00_2 = atlas.load(i00 + 2);  // #1637 #1639
                                    const float p01_2 = atlas.load(i01 + 2);  // #1640 #1642
                                    const float p10_2 = atlas.load(i10 + 2);  // #1643 #1645
                                    const float p11_2 = atlas.load(i11 + 2);  // #1646 #1648
                                    blue_2_state = (((p00_2 * (1.0f - ax)) + (p01_2 * ax)) * (1.0f - ay)) + (((p10_2 * (1.0f - ax)) + (p11_2 * ax)) * ay);  // #1649 #1650 #1651 #1652 #1653 #1654 #1655 #1656 #1657 #1658 #1659 #1660 #3730
                                    error_3_state = 0;  // #3731
                                    green_2_state = green_1;  // #3732
                                    red_2_state = red_1;  // #3733
                                } else {
                                    blue_2_state = cast_29;  // #3734
                                    error_3_state = 1;  // #3735
                                    green_2_state = cast_28;  // #3736
                                    red_2_state = cast_27;  // #3737
                                }
                                const float blue_2 = (float)(blue_2_state);  // #3738
                                const int32_t error_3 = (int32_t)(error_3_state);  // #3739
                                const float green_2 = (float)(green_2_state);  // #3740
                                const float red_2 = (float)(red_2_state);  // #3741
                                blue_7_state = blue_2;  // #3742
                                error_4_state = error_3;  // #3743
                                green_7_state = green_2;  // #3744
                                red_7_state = red_2;  // #3745
                            } else {
                                const float red_3 = (float)(0.0f);  // #1664
                                const float green_3 = (float)(0.0f);  // #1665
                                const float blue_3 = (float)(0.0f);  // #1666
                                const bool cmp_68 = u_2 >= 0.0f;  // #1667
                                bool choice_42_state = false;  // #3746
                                if (cmp_68) {  // #1708
                                    const bool cmp_69 = u_2 <= 1.0f;  // #1668
                                    bool choice_41_state = false;  // #3747
                                    if (cmp_69) {  // #1705
                                        const bool cmp_70 = v_2 >= 0.0f;  // #1669
                                        bool choice_40_state = false;  // #3748
                                        if (cmp_70) {  // #1702
                                            const bool cmp_71 = v_2 <= 1.0f;  // #1670
                                            bool choice_39_state = false;  // #3749
                                            if (cmp_71) {  // #1699
                                                const bool cmp_72 = lo_width > 0LL;  // #1671
                                                bool choice_38_state = false;  // #3750
                                                if (cmp_72) {  // #1696
                                                    const bool cmp_73 = lo_height > 0LL;  // #1672
                                                    bool choice_37_state = false;  // #3751
                                                    if (cmp_73) {  // #1693
                                                        const bool cmp_74 = lo_width < 2147483648LL;  // #1673
                                                        bool choice_36_state = false;  // #3752
                                                        if (cmp_74) {  // #1690
                                                            const bool cmp_75 = lo_height < 2147483648LL;  // #1674
                                                            bool choice_35_state = false;  // #3753
                                                            if (cmp_75) {  // #1687
                                                                const bool cmp_76 = (lo_width * lo_height) < 2147483648LL;  // #1675 #1676
                                                                bool choice_34_state = false;  // #3754
                                                                if (cmp_76) {  // #1684
                                                                    const bool cmp_77 = lo_offset >= 0LL;  // #1677
                                                                    bool choice_33_state = false;  // #3755
                                                                    if (cmp_77) {  // #1681
                                                                        choice_33_state = lo_offset < texels;  // #1678 #3756
                                                                    } else {
                                                                        choice_33_state = false;  // #3757
                                                                    }
                                                                    choice_34_state = (bool)(choice_33_state);  // #3758 #3759
                                                                } else {
                                                                    choice_34_state = false;  // #3760
                                                                }
                                                                choice_35_state = (bool)(choice_34_state);  // #3761 #3762
                                                            } else {
                                                                choice_35_state = false;  // #3763
                                                            }
                                                            choice_36_state = (bool)(choice_35_state);  // #3764 #3765
                                                        } else {
                                                            choice_36_state = false;  // #3766
                                                        }
                                                        choice_37_state = (bool)(choice_36_state);  // #3767 #3768
                                                    } else {
                                                        choice_37_state = false;  // #3769
                                                    }
                                                    choice_38_state = (bool)(choice_37_state);  // #3770 #3771
                                                } else {
                                                    choice_38_state = false;  // #3772
                                                }
                                                choice_39_state = (bool)(choice_38_state);  // #3773 #3774
                                            } else {
                                                choice_39_state = false;  // #3775
                                            }
                                            choice_40_state = (bool)(choice_39_state);  // #3776 #3777
                                        } else {
                                            choice_40_state = false;  // #3778
                                        }
                                        choice_41_state = (bool)(choice_40_state);  // #3779 #3780
                                    } else {
                                        choice_41_state = false;  // #3781
                                    }
                                    choice_42_state = (bool)(choice_41_state);  // #3782 #3783
                                } else {
                                    choice_42_state = false;  // #3784
                                }
                                const bool choice_42 = (bool)(choice_42_state);  // #3785
                                float blue_6_state = 0.0f;  // #3786
                                float green_6_state = 0.0f;  // #3787
                                int32_t invalid_1_state = 0;  // #3788
                                float red_6_state = 0.0f;  // #3789
                                if (choice_42) {  // #1886
                                    const float x_1 = (u_2 * (float)(lo_width)) - 0.5f;  // #1709 #1710 #1711
                                    const float y_1 = (v_2 * (float)(lo_height)) - 0.5f;  // #1712 #1713 #1714
                                    const int64_t truncated = (int64_t)(x_1);  // #1715
                                    const bool cmp_79 = (float)(truncated) > x_1;  // #1716 #1717
                                    int64_t x0_1_state = 0LL;  // #3790
                                    if (cmp_79) {  // #1721
                                        x0_1_state = truncated - 1LL;  // #1718 #3791
                                    } else {
                                        x0_1_state = truncated;  // #3792
                                    }
                                    const int64_t x0_1 = (int64_t)(x0_1_state);  // #3793
                                    const int64_t truncated_2 = (int64_t)(y_1);  // #1722
                                    const bool cmp_80 = (float)(truncated_2) > y_1;  // #1723 #1724
                                    int64_t y0_1_state = 0LL;  // #3794
                                    if (cmp_80) {  // #1728
                                        y0_1_state = truncated_2 - 1LL;  // #1725 #3795
                                    } else {
                                        y0_1_state = truncated_2;  // #3796
                                    }
                                    const int64_t y0_1 = (int64_t)(y0_1_state);  // #3797
                                    const float ax_1 = x_1 - (float)(x0_1);  // #1729 #1730
                                    const float ay_1 = y_1 - (float)(y0_1);  // #1731 #1732
                                    const bool cmp_81 = x0_1 < 0LL;  // #1736
                                    int64_t xa_state = 0LL;  // #3798
                                    if (cmp_81) {  // #1745
                                        xa_state = x0_1 + lo_width;  // #1737 #3799
                                    } else {
                                        const bool cmp_82 = x0_1 >= lo_width;  // #1738
                                        int64_t result_3_state = 0LL;  // #3800
                                        if (cmp_82) {  // #1742
                                            result_3_state = x0_1 - lo_width;  // #1739 #3801
                                        } else {
                                            result_3_state = x0_1;  // #3802
                                        }
                                        xa_state = (int64_t)(result_3_state);  // #3803 #3804
                                    }
                                    const int64_t xa = (int64_t)(xa_state);  // #3805
                                    const int64_t add_181 = x0_1 + 1LL;  // #1746
                                    const bool cmp_83 = add_181 < 0LL;  // #1750
                                    int64_t xb_state = 0LL;  // #3806
                                    if (cmp_83) {  // #1759
                                        xb_state = add_181 + lo_width;  // #1751 #3807
                                    } else {
                                        const bool cmp_84 = add_181 >= lo_width;  // #1752
                                        int64_t result_7_state = 0LL;  // #3808
                                        if (cmp_84) {  // #1756
                                            result_7_state = add_181 - lo_width;  // #1753 #3809
                                        } else {
                                            result_7_state = add_181;  // #3810
                                        }
                                        xb_state = (int64_t)(result_7_state);  // #3811 #3812
                                    }
                                    const int64_t xb = (int64_t)(xb_state);  // #3813
                                    const bool cmp_85 = y0_1 < 0LL;  // #1763
                                    int64_t ya_state = 0LL;  // #3814
                                    if (cmp_85) {  // #1772
                                        ya_state = y0_1 + lo_height;  // #1764 #3815
                                    } else {
                                        const bool cmp_86 = y0_1 >= lo_height;  // #1765
                                        int64_t result_11_state = 0LL;  // #3816
                                        if (cmp_86) {  // #1769
                                            result_11_state = y0_1 - lo_height;  // #1766 #3817
                                        } else {
                                            result_11_state = y0_1;  // #3818
                                        }
                                        ya_state = (int64_t)(result_11_state);  // #3819 #3820
                                    }
                                    const int64_t ya = (int64_t)(ya_state);  // #3821
                                    const int64_t add_182 = y0_1 + 1LL;  // #1773
                                    const bool cmp_87 = add_182 < 0LL;  // #1777
                                    int64_t yb_state = 0LL;  // #3822
                                    if (cmp_87) {  // #1786
                                        yb_state = add_182 + lo_height;  // #1778 #3823
                                    } else {
                                        const bool cmp_88 = add_182 >= lo_height;  // #1779
                                        int64_t result_15_state = 0LL;  // #3824
                                        if (cmp_88) {  // #1783
                                            result_15_state = add_182 - lo_height;  // #1780 #3825
                                        } else {
                                            result_15_state = add_182;  // #3826
                                        }
                                        yb_state = (int64_t)(result_15_state);  // #3827 #3828
                                    }
                                    const int64_t yb = (int64_t)(yb_state);  // #3829
                                    const int64_t last_2 = (lo_offset + (Max(ya, yb) * lo_width)) + Max(xa, xb);  // #1787 #1788 #1789 #1790 #1791
                                    const bool cmp_89 = last_2 < texels;  // #1792
                                    float blue_5_state = 0.0f;  // #3830
                                    float green_5_state = 0.0f;  // #3831
                                    int32_t invalid_state = 0;  // #3832
                                    float red_5_state = 0.0f;  // #3833
                                    if (cmp_89) {  // #1883
                                        const int64_t add_184 = lo_offset + (ya * lo_width);  // #1793 #1794
                                        const int64_t i00_1 = 3LL * (add_184 + xa);  // #1795 #1796
                                        const int64_t i01_1 = 3LL * (add_184 + xb);  // #1799 #1800
                                        const int64_t add_188 = lo_offset + (yb * lo_width);  // #1801 #1802
                                        const int64_t i10_1 = 3LL * (add_188 + xa);  // #1803 #1804
                                        const int64_t i11_1 = 3LL * (add_188 + xb);  // #1807 #1808
                                        const float p00_3 = atlas.load(i00_1);  // #1811
                                        const float p01_3 = atlas.load(i01_1);  // #1814
                                        const float p10_3 = atlas.load(i10_1);  // #1817
                                        const float p11_3 = atlas.load(i11_1);  // #1820
                                        const float red_4 = (((p00_3 * (1.0f - ax_1)) + (p01_3 * ax_1)) * (1.0f - ay_1)) + (((p10_3 * (1.0f - ax_1)) + (p11_3 * ax_1)) * ay_1);  // #1821 #1822 #1823 #1824 #1825 #1826 #1827 #1828 #1829 #1830 #1831 #1832
                                        const float p00_4 = atlas.load(i00_1 + 1LL);  // #1833 #1835
                                        const float p01_4 = atlas.load(i01_1 + 1LL);  // #1836 #1838
                                        const float p10_4 = atlas.load(i10_1 + 1LL);  // #1839 #1841
                                        const float p11_4 = atlas.load(i11_1 + 1LL);  // #1842 #1844
                                        const float green_4 = (((p00_4 * (1.0f - ax_1)) + (p01_4 * ax_1)) * (1.0f - ay_1)) + (((p10_4 * (1.0f - ax_1)) + (p11_4 * ax_1)) * ay_1);  // #1845 #1846 #1847 #1848 #1849 #1850 #1851 #1852 #1853 #1854 #1855 #1856
                                        const float p00_5 = atlas.load(i00_1 + 2LL);  // #1857 #1859
                                        const float p01_5 = atlas.load(i01_1 + 2LL);  // #1860 #1862
                                        const float p10_5 = atlas.load(i10_1 + 2LL);  // #1863 #1865
                                        const float p11_5 = atlas.load(i11_1 + 2LL);  // #1866 #1868
                                        blue_5_state = (((p00_5 * (1.0f - ax_1)) + (p01_5 * ax_1)) * (1.0f - ay_1)) + (((p10_5 * (1.0f - ax_1)) + (p11_5 * ax_1)) * ay_1);  // #1869 #1870 #1871 #1872 #1873 #1874 #1875 #1876 #1877 #1878 #1879 #1880 #3834
                                        green_5_state = green_4;  // #3835
                                        invalid_state = 0;  // #3836
                                        red_5_state = red_4;  // #3837
                                    } else {
                                        blue_5_state = blue_3;  // #3838
                                        green_5_state = green_3;  // #3839
                                        invalid_state = 1;  // #3840
                                        red_5_state = red_3;  // #3841
                                    }
                                    const float blue_5 = (float)(blue_5_state);  // #3842
                                    const float green_5 = (float)(green_5_state);  // #3843
                                    const int32_t invalid = (int32_t)(invalid_state);  // #3844
                                    const float red_5 = (float)(red_5_state);  // #3845
                                    blue_6_state = blue_5;  // #3846
                                    green_6_state = green_5;  // #3847
                                    invalid_1_state = invalid;  // #3848
                                    red_6_state = red_5;  // #3849
                                } else {
                                    blue_6_state = blue_3;  // #3850
                                    green_6_state = green_3;  // #3851
                                    invalid_1_state = 1;  // #3852
                                    red_6_state = red_3;  // #3853
                                }
                                const float blue_6 = (float)(blue_6_state);  // #3854
                                const float green_6 = (float)(green_6_state);  // #3855
                                const int32_t invalid_1 = (int32_t)(invalid_1_state);  // #3856
                                const float red_6 = (float)(red_6_state);  // #3857
                                blue_7_state = blue_6;  // #3858
                                error_4_state = invalid_1;  // #3859
                                green_7_state = green_6;  // #3860
                                red_7_state = red_6;  // #3861
                            }
                            const float blue_7 = (float)(blue_7_state);  // #3862
                            const int32_t error_4 = (int32_t)(error_4_state);  // #3863
                            const float green_7 = (float)(green_7_state);  // #3864
                            const float red_7 = (float)(red_7_state);  // #3865
                            const int32_t error_5 = error_carry | error_4;  // #1890
                            const bool cmp_90 = weight != 0.0f;  // #1891
                            int32_t error_10_state = 0;  // #3866
                            float lb_1_state = 0.0f;  // #3867
                            float lg_1_state = 0.0f;  // #3868
                            float lr_1_state = 0.0f;  // #3869
                            if (cmp_90) {  // #2308
                                const float cast_44 = (float)(0.0f);  // #1892
                                const float cast_45 = (float)(0.0f);  // #1893
                                const float cast_46 = (float)(0.0f);  // #1894
                                const bool cmp_91 = hi_width > 0LL;  // #1896
                                bool choice_48_state = false;  // #3870
                                if (cmp_91) {  // #1922
                                    const bool cmp_92 = hi_height > 0LL;  // #1897
                                    bool choice_47_state = false;  // #3871
                                    if (cmp_92) {  // #1919
                                        const bool cmp_93 = hi_width < 8388608LL;  // #1898
                                        bool choice_46_state = false;  // #3872
                                        if (cmp_93) {  // #1916
                                            const bool cmp_94 = hi_height < 8388608LL;  // #1899
                                            bool choice_45_state = false;  // #3873
                                            if (cmp_94) {  // #1913
                                                const bool cmp_95 = hi_offset >= 0LL;  // #1900
                                                bool choice_44_state = false;  // #3874
                                                if (cmp_95) {  // #1910
                                                    const bool cmp_96 = (hi_offset + (hi_width * hi_height)) <= texels;  // #1901 #1902 #1903
                                                    bool choice_43_state = false;  // #3875
                                                    if (cmp_96) {  // #1907
                                                        choice_43_state = texels <= 715827882LL;  // #1904 #3876
                                                    } else {
                                                        choice_43_state = false;  // #3877
                                                    }
                                                    choice_44_state = (bool)(choice_43_state);  // #3878 #3879
                                                } else {
                                                    choice_44_state = false;  // #3880
                                                }
                                                choice_45_state = (bool)(choice_44_state);  // #3881 #3882
                                            } else {
                                                choice_45_state = false;  // #3883
                                            }
                                            choice_46_state = (bool)(choice_45_state);  // #3884 #3885
                                        } else {
                                            choice_46_state = false;  // #3886
                                        }
                                        choice_47_state = (bool)(choice_46_state);  // #3887 #3888
                                    } else {
                                        choice_47_state = false;  // #3889
                                    }
                                    choice_48_state = (bool)(choice_47_state);  // #3890 #3891
                                } else {
                                    choice_48_state = false;  // #3892
                                }
                                const bool choice_48 = (bool)(choice_48_state);  // #3893
                                float blue_14_state = 0.0f;  // #3894
                                int32_t error_8_state = 0;  // #3895
                                float green_14_state = 0.0f;  // #3896
                                float red_14_state = 0.0f;  // #3897
                                if (choice_48) {  // #2292
                                    const bool cmp_98 = u_2 >= 0.0f;  // #1923
                                    bool choice_51_state = false;  // #3898
                                    if (cmp_98) {  // #1935
                                        const bool cmp_99 = u_2 <= 1.0f;  // #1924
                                        bool choice_50_state = false;  // #3899
                                        if (cmp_99) {  // #1932
                                            const bool cmp_100 = v_2 >= 0.0f;  // #1925
                                            bool choice_49_state = false;  // #3900
                                            if (cmp_100) {  // #1929
                                                choice_49_state = v_2 <= 1.0f;  // #1926 #3901
                                            } else {
                                                choice_49_state = false;  // #3902
                                            }
                                            choice_50_state = (bool)(choice_49_state);  // #3903 #3904
                                        } else {
                                            choice_50_state = false;  // #3905
                                        }
                                        choice_51_state = (bool)(choice_50_state);  // #3906 #3907
                                    } else {
                                        choice_51_state = false;  // #3908
                                    }
                                    const bool choice_51 = (bool)(choice_51_state);  // #3909
                                    float blue_9_state = 0.0f;  // #3910
                                    int32_t error_7_state = 0;  // #3911
                                    float green_9_state = 0.0f;  // #3912
                                    float red_9_state = 0.0f;  // #3913
                                    if (choice_51) {  // #2066
                                        const int32_t w_4 = (int32_t)(hi_width);  // #1936
                                        const int32_t h_2 = (int32_t)(hi_height);  // #1937
                                        const float x_2 = (u_2 * (float)(w_4)) - 0.5f;  // #1938 #1939 #1940
                                        const float y_2 = (v_2 * (float)(h_2)) - 0.5f;  // #1941 #1942 #1943
                                        const bool cmp_102 = x_2 >= 0.0f;  // #1944
                                        int32_t x0_2_state = 0;  // #3914
                                        if (cmp_102) {  // #1948
                                            x0_2_state = (int32_t)(x_2);  // #1945 #3915
                                        } else {
                                            x0_2_state = -1;  // #3916
                                        }
                                        const int32_t x0_2 = (int32_t)(x0_2_state);  // #3917
                                        const bool cmp_103 = y_2 >= 0.0f;  // #1949
                                        int32_t y0_2_state = 0;  // #3918
                                        if (cmp_103) {  // #1953
                                            y0_2_state = (int32_t)(y_2);  // #1950 #3919
                                        } else {
                                            y0_2_state = -1;  // #3920
                                        }
                                        const int32_t y0_2 = (int32_t)(y0_2_state);  // #3921
                                        const int32_t x1_1 = x0_2 + 1;  // #1954
                                        const int32_t y1_1 = y0_2 + 1;  // #1955
                                        const float ax_2 = x_2 - (float)(x0_2);  // #1956 #1957
                                        const float ay_2 = y_2 - (float)(y0_2);  // #1958 #1959
                                        const bool cmp_104 = x0_2 >= 0;  // #1960
                                        int32_t lx_1_state = 0;  // #3922
                                        if (cmp_104) {  // #1964
                                            lx_1_state = x0_2;  // #3923
                                        } else {
                                            lx_1_state = w_4 - 1;  // #1961 #3924
                                        }
                                        const int32_t lx_1 = (int32_t)(lx_1_state);  // #3925
                                        const bool cmp_105 = x1_1 < w_4;  // #1965
                                        int32_t rx_2_state = 0;  // #3926
                                        if (cmp_105) {  // #1968
                                            rx_2_state = x1_1;  // #3927
                                        } else {
                                            rx_2_state = 0;  // #3928
                                        }
                                        const int32_t rx_2 = (int32_t)(rx_2_state);  // #3929
                                        const bool cmp_106 = y0_2 >= 0;  // #1969
                                        int32_t ly_1_state = 0;  // #3930
                                        if (cmp_106) {  // #1973
                                            ly_1_state = y0_2;  // #3931
                                        } else {
                                            ly_1_state = h_2 - 1;  // #1970 #3932
                                        }
                                        const int32_t ly_1 = (int32_t)(ly_1_state);  // #3933
                                        const bool cmp_107 = y1_1 < h_2;  // #1974
                                        int32_t ry_2_state = 0;  // #3934
                                        if (cmp_107) {  // #1977
                                            ry_2_state = y1_1;  // #3935
                                        } else {
                                            ry_2_state = 0;  // #3936
                                        }
                                        const int32_t ry_2 = (int32_t)(ry_2_state);  // #3937
                                        const int32_t cast_53 = (int32_t)(hi_offset);  // #1978
                                        const int32_t row0_1 = cast_53 + (ly_1 * w_4);  // #1979 #1980
                                        const int32_t row1_1 = cast_53 + (ry_2 * w_4);  // #1982 #1983
                                        const int32_t i00_2 = 3 * (row0_1 + lx_1);  // #1984 #1985
                                        const int32_t i01_2 = 3 * (row0_1 + rx_2);  // #1986 #1987
                                        const int32_t i10_2 = 3 * (row1_1 + lx_1);  // #1988 #1989
                                        const int32_t i11_2 = 3 * (row1_1 + rx_2);  // #1990 #1991
                                        const float p00_6 = atlas.load(i00_2);  // #1994
                                        const float p01_6 = atlas.load(i01_2);  // #1997
                                        const float p10_6 = atlas.load(i10_2);  // #2000
                                        const float p11_6 = atlas.load(i11_2);  // #2003
                                        const float red_8 = (((p00_6 * (1.0f - ax_2)) + (p01_6 * ax_2)) * (1.0f - ay_2)) + (((p10_6 * (1.0f - ax_2)) + (p11_6 * ax_2)) * ay_2);  // #2004 #2005 #2006 #2007 #2008 #2009 #2010 #2011 #2012 #2013 #2014 #2015
                                        const float p00_7 = atlas.load(i00_2 + 1);  // #2016 #2018
                                        const float p01_7 = atlas.load(i01_2 + 1);  // #2019 #2021
                                        const float p10_7 = atlas.load(i10_2 + 1);  // #2022 #2024
                                        const float p11_7 = atlas.load(i11_2 + 1);  // #2025 #2027
                                        const float green_8 = (((p00_7 * (1.0f - ax_2)) + (p01_7 * ax_2)) * (1.0f - ay_2)) + (((p10_7 * (1.0f - ax_2)) + (p11_7 * ax_2)) * ay_2);  // #2028 #2029 #2030 #2031 #2032 #2033 #2034 #2035 #2036 #2037 #2038 #2039
                                        const float p00_8 = atlas.load(i00_2 + 2);  // #2040 #2042
                                        const float p01_8 = atlas.load(i01_2 + 2);  // #2043 #2045
                                        const float p10_8 = atlas.load(i10_2 + 2);  // #2046 #2048
                                        const float p11_8 = atlas.load(i11_2 + 2);  // #2049 #2051
                                        blue_9_state = (((p00_8 * (1.0f - ax_2)) + (p01_8 * ax_2)) * (1.0f - ay_2)) + (((p10_8 * (1.0f - ax_2)) + (p11_8 * ax_2)) * ay_2);  // #2052 #2053 #2054 #2055 #2056 #2057 #2058 #2059 #2060 #2061 #2062 #2063 #3938
                                        error_7_state = 0;  // #3939
                                        green_9_state = green_8;  // #3940
                                        red_9_state = red_8;  // #3941
                                    } else {
                                        blue_9_state = cast_46;  // #3942
                                        error_7_state = 1;  // #3943
                                        green_9_state = cast_45;  // #3944
                                        red_9_state = cast_44;  // #3945
                                    }
                                    const float blue_9 = (float)(blue_9_state);  // #3946
                                    const int32_t error_7 = (int32_t)(error_7_state);  // #3947
                                    const float green_9 = (float)(green_9_state);  // #3948
                                    const float red_9 = (float)(red_9_state);  // #3949
                                    blue_14_state = blue_9;  // #3950
                                    error_8_state = error_7;  // #3951
                                    green_14_state = green_9;  // #3952
                                    red_14_state = red_9;  // #3953
                                } else {
                                    const float red_10 = (float)(0.0f);  // #2067
                                    const float green_10 = (float)(0.0f);  // #2068
                                    const float blue_10 = (float)(0.0f);  // #2069
                                    const bool cmp_108 = u_2 >= 0.0f;  // #2070
                                    bool choice_61_state = false;  // #3954
                                    if (cmp_108) {  // #2111
                                        const bool cmp_109 = u_2 <= 1.0f;  // #2071
                                        bool choice_60_state = false;  // #3955
                                        if (cmp_109) {  // #2108
                                            const bool cmp_npub = v_2 >= 0.0f;  // #2072
                                            bool choice_59_state = false;  // #3956
                                            if (cmp_npub) {  // #2105
                                                const bool cmp_111 = v_2 <= 1.0f;  // #2073
                                                bool choice_58_state = false;  // #3957
                                                if (cmp_111) {  // #2102
                                                    const bool cmp_112 = hi_width > 0LL;  // #2074
                                                    bool choice_57_state = false;  // #3958
                                                    if (cmp_112) {  // #2099
                                                        const bool cmp_113 = hi_height > 0LL;  // #2075
                                                        bool choice_56_state = false;  // #3959
                                                        if (cmp_113) {  // #2096
                                                            const bool cmp_114 = hi_width < 2147483648LL;  // #2076
                                                            bool choice_55_state = false;  // #3960
                                                            if (cmp_114) {  // #2093
                                                                const bool cmp_115 = hi_height < 2147483648LL;  // #2077
                                                                bool choice_54_state = false;  // #3961
                                                                if (cmp_115) {  // #2090
                                                                    const bool cmp_116 = (hi_width * hi_height) < 2147483648LL;  // #2078 #2079
                                                                    bool choice_53_state = false;  // #3962
                                                                    if (cmp_116) {  // #2087
                                                                        const bool cmp_117 = hi_offset >= 0LL;  // #2080
                                                                        bool choice_52_state = false;  // #3963
                                                                        if (cmp_117) {  // #2084
                                                                            choice_52_state = hi_offset < texels;  // #2081 #3964
                                                                        } else {
                                                                            choice_52_state = false;  // #3965
                                                                        }
                                                                        choice_53_state = (bool)(choice_52_state);  // #3966 #3967
                                                                    } else {
                                                                        choice_53_state = false;  // #3968
                                                                    }
                                                                    choice_54_state = (bool)(choice_53_state);  // #3969 #3970
                                                                } else {
                                                                    choice_54_state = false;  // #3971
                                                                }
                                                                choice_55_state = (bool)(choice_54_state);  // #3972 #3973
                                                            } else {
                                                                choice_55_state = false;  // #3974
                                                            }
                                                            choice_56_state = (bool)(choice_55_state);  // #3975 #3976
                                                        } else {
                                                            choice_56_state = false;  // #3977
                                                        }
                                                        choice_57_state = (bool)(choice_56_state);  // #3978 #3979
                                                    } else {
                                                        choice_57_state = false;  // #3980
                                                    }
                                                    choice_58_state = (bool)(choice_57_state);  // #3981 #3982
                                                } else {
                                                    choice_58_state = false;  // #3983
                                                }
                                                choice_59_state = (bool)(choice_58_state);  // #3984 #3985
                                            } else {
                                                choice_59_state = false;  // #3986
                                            }
                                            choice_60_state = (bool)(choice_59_state);  // #3987 #3988
                                        } else {
                                            choice_60_state = false;  // #3989
                                        }
                                        choice_61_state = (bool)(choice_60_state);  // #3990 #3991
                                    } else {
                                        choice_61_state = false;  // #3992
                                    }
                                    const bool choice_61 = (bool)(choice_61_state);  // #3993
                                    float blue_13_state = 0.0f;  // #3994
                                    float green_13_state = 0.0f;  // #3995
                                    int32_t invalid_3_state = 0;  // #3996
                                    float red_13_state = 0.0f;  // #3997
                                    if (choice_61) {  // #2289
                                        const float x_3 = (u_2 * (float)(hi_width)) - 0.5f;  // #2112 #2113 #2114
                                        const float y_3 = (v_2 * (float)(hi_height)) - 0.5f;  // #2115 #2116 #2117
                                        const int64_t truncated_4 = (int64_t)(x_3);  // #2118
                                        const bool cmp_119 = (float)(truncated_4) > x_3;  // #2119 #2120
                                        int64_t x0_3_state = 0LL;  // #3998
                                        if (cmp_119) {  // #2124
                                            x0_3_state = truncated_4 - 1LL;  // #2121 #3999
                                        } else {
                                            x0_3_state = truncated_4;  // #4000
                                        }
                                        const int64_t x0_3 = (int64_t)(x0_3_state);  // #4001
                                        const int64_t truncated_6 = (int64_t)(y_3);  // #2125
                                        const bool cmp_120 = (float)(truncated_6) > y_3;  // #2126 #2127
                                        int64_t y0_3_state = 0LL;  // #4002
                                        if (cmp_120) {  // #2131
                                            y0_3_state = truncated_6 - 1LL;  // #2128 #4003
                                        } else {
                                            y0_3_state = truncated_6;  // #4004
                                        }
                                        const int64_t y0_3 = (int64_t)(y0_3_state);  // #4005
                                        const float ax_3 = x_3 - (float)(x0_3);  // #2132 #2133
                                        const float ay_3 = y_3 - (float)(y0_3);  // #2134 #2135
                                        const bool cmp_121 = x0_3 < 0LL;  // #2139
                                        int64_t xa_1_state = 0LL;  // #4006
                                        if (cmp_121) {  // #2148
                                            xa_1_state = x0_3 + hi_width;  // #2140 #4007
                                        } else {
                                            const bool cmp_122 = x0_3 >= hi_width;  // #2141
                                            int64_t result_19_state = 0LL;  // #4008
                                            if (cmp_122) {  // #2145
                                                result_19_state = x0_3 - hi_width;  // #2142 #4009
                                            } else {
                                                result_19_state = x0_3;  // #4010
                                            }
                                            xa_1_state = (int64_t)(result_19_state);  // #4011 #4012
                                        }
                                        const int64_t xa_1 = (int64_t)(xa_1_state);  // #4013
                                        const int64_t add_233 = x0_3 + 1LL;  // #2149
                                        const bool cmp_123 = add_233 < 0LL;  // #2153
                                        int64_t xb_1_state = 0LL;  // #4014
                                        if (cmp_123) {  // #2162
                                            xb_1_state = add_233 + hi_width;  // #2154 #4015
                                        } else {
                                            const bool cmp_124 = add_233 >= hi_width;  // #2155
                                            int64_t result_23_state = 0LL;  // #4016
                                            if (cmp_124) {  // #2159
                                                result_23_state = add_233 - hi_width;  // #2156 #4017
                                            } else {
                                                result_23_state = add_233;  // #4018
                                            }
                                            xb_1_state = (int64_t)(result_23_state);  // #4019 #4020
                                        }
                                        const int64_t xb_1 = (int64_t)(xb_1_state);  // #4021
                                        const bool cmp_125 = y0_3 < 0LL;  // #2166
                                        int64_t ya_1_state = 0LL;  // #4022
                                        if (cmp_125) {  // #2175
                                            ya_1_state = y0_3 + hi_height;  // #2167 #4023
                                        } else {
                                            const bool cmp_126 = y0_3 >= hi_height;  // #2168
                                            int64_t result_27_state = 0LL;  // #4024
                                            if (cmp_126) {  // #2172
                                                result_27_state = y0_3 - hi_height;  // #2169 #4025
                                            } else {
                                                result_27_state = y0_3;  // #4026
                                            }
                                            ya_1_state = (int64_t)(result_27_state);  // #4027 #4028
                                        }
                                        const int64_t ya_1 = (int64_t)(ya_1_state);  // #4029
                                        const int64_t add_234 = y0_3 + 1LL;  // #2176
                                        const bool cmp_127 = add_234 < 0LL;  // #2180
                                        int64_t yb_1_state = 0LL;  // #4030
                                        if (cmp_127) {  // #2189
                                            yb_1_state = add_234 + hi_height;  // #2181 #4031
                                        } else {
                                            const bool cmp_128 = add_234 >= hi_height;  // #2182
                                            int64_t result_31_state = 0LL;  // #4032
                                            if (cmp_128) {  // #2186
                                                result_31_state = add_234 - hi_height;  // #2183 #4033
                                            } else {
                                                result_31_state = add_234;  // #4034
                                            }
                                            yb_1_state = (int64_t)(result_31_state);  // #4035 #4036
                                        }
                                        const int64_t yb_1 = (int64_t)(yb_1_state);  // #4037
                                        const int64_t last_3 = (hi_offset + (Max(ya_1, yb_1) * hi_width)) + Max(xa_1, xb_1);  // #2190 #2191 #2192 #2193 #2194
                                        const bool cmp_129 = last_3 < texels;  // #2195
                                        float blue_12_state = 0.0f;  // #4038
                                        float green_12_state = 0.0f;  // #4039
                                        int32_t invalid_2_state = 0;  // #4040
                                        float red_12_state = 0.0f;  // #4041
                                        if (cmp_129) {  // #2286
                                            const int64_t add_236 = hi_offset + (ya_1 * hi_width);  // #2196 #2197
                                            const int64_t i00_3 = 3LL * (add_236 + xa_1);  // #2198 #2199
                                            const int64_t i01_3 = 3LL * (add_236 + xb_1);  // #2202 #2203
                                            const int64_t add_240 = hi_offset + (yb_1 * hi_width);  // #2204 #2205
                                            const int64_t i10_3 = 3LL * (add_240 + xa_1);  // #2206 #2207
                                            const int64_t i11_3 = 3LL * (add_240 + xb_1);  // #2210 #2211
                                            const float p00_9 = atlas.load(i00_3);  // #2214
                                            const float p01_9 = atlas.load(i01_3);  // #2217
                                            const float p10_9 = atlas.load(i10_3);  // #2220
                                            const float p11_9 = atlas.load(i11_3);  // #2223
                                            const float red_11 = (((p00_9 * (1.0f - ax_3)) + (p01_9 * ax_3)) * (1.0f - ay_3)) + (((p10_9 * (1.0f - ax_3)) + (p11_9 * ax_3)) * ay_3);  // #2224 #2225 #2226 #2227 #2228 #2229 #2230 #2231 #2232 #2233 #2234 #2235
                                            const float p00_10 = atlas.load(i00_3 + 1LL);  // #2236 #2238
                                            const float p01_10 = atlas.load(i01_3 + 1LL);  // #2239 #2241
                                            const float p10_10 = atlas.load(i10_3 + 1LL);  // #2242 #2244
                                            const float p11_10 = atlas.load(i11_3 + 1LL);  // #2245 #2247
                                            const float green_11 = (((p00_10 * (1.0f - ax_3)) + (p01_10 * ax_3)) * (1.0f - ay_3)) + (((p10_10 * (1.0f - ax_3)) + (p11_10 * ax_3)) * ay_3);  // #2248 #2249 #2250 #2251 #2252 #2253 #2254 #2255 #2256 #2257 #2258 #2259
                                            const float p00_11 = atlas.load(i00_3 + 2LL);  // #2260 #2262
                                            const float p01_11 = atlas.load(i01_3 + 2LL);  // #2263 #2265
                                            const float p10_11 = atlas.load(i10_3 + 2LL);  // #2266 #2268
                                            const float p11_11 = atlas.load(i11_3 + 2LL);  // #2269 #2271
                                            blue_12_state = (((p00_11 * (1.0f - ax_3)) + (p01_11 * ax_3)) * (1.0f - ay_3)) + (((p10_11 * (1.0f - ax_3)) + (p11_11 * ax_3)) * ay_3);  // #2272 #2273 #2274 #2275 #2276 #2277 #2278 #2279 #2280 #2281 #2282 #2283 #4042
                                            green_12_state = green_11;  // #4043
                                            invalid_2_state = 0;  // #4044
                                            red_12_state = red_11;  // #4045
                                        } else {
                                            blue_12_state = blue_10;  // #4046
                                            green_12_state = green_10;  // #4047
                                            invalid_2_state = 1;  // #4048
                                            red_12_state = red_10;  // #4049
                                        }
                                        const float blue_12 = (float)(blue_12_state);  // #4050
                                        const float green_12 = (float)(green_12_state);  // #4051
                                        const int32_t invalid_2 = (int32_t)(invalid_2_state);  // #4052
                                        const float red_12 = (float)(red_12_state);  // #4053
                                        blue_13_state = blue_12;  // #4054
                                        green_13_state = green_12;  // #4055
                                        invalid_3_state = invalid_2;  // #4056
                                        red_13_state = red_12;  // #4057
                                    } else {
                                        blue_13_state = blue_10;  // #4058
                                        green_13_state = green_10;  // #4059
                                        invalid_3_state = 1;  // #4060
                                        red_13_state = red_10;  // #4061
                                    }
                                    const float blue_13 = (float)(blue_13_state);  // #4062
                                    const float green_13 = (float)(green_13_state);  // #4063
                                    const int32_t invalid_3 = (int32_t)(invalid_3_state);  // #4064
                                    const float red_13 = (float)(red_13_state);  // #4065
                                    blue_14_state = blue_13;  // #4066
                                    error_8_state = invalid_3;  // #4067
                                    green_14_state = green_13;  // #4068
                                    red_14_state = red_13;  // #4069
                                }
                                const float blue_14 = (float)(blue_14_state);  // #4070
                                const int32_t error_8 = (int32_t)(error_8_state);  // #4071
                                const float green_14 = (float)(green_14_state);  // #4072
                                const float red_14 = (float)(red_14_state);  // #4073
                                const int32_t error_9 = error_5 | error_8;  // #2293
                                const float lr = (red_7 * (1.0f - weight)) + (red_14 * weight);  // #2294 #2295 #2296 #2297
                                const float lg = (green_7 * (1.0f - weight)) + (green_14 * weight);  // #2298 #2299 #2300 #2301
                                const float lb = (blue_7 * (1.0f - weight)) + (blue_14 * weight);  // #2302 #2303 #2304 #2305
                                error_10_state = error_9;  // #4074
                                lb_1_state = lb;  // #4075
                                lg_1_state = lg;  // #4076
                                lr_1_state = lr;  // #4077
                            } else {
                                error_10_state = error_5;  // #4078
                                lb_1_state = blue_7;  // #4079
                                lg_1_state = green_7;  // #4080
                                lr_1_state = red_7;  // #4081
                            }
                            const int32_t error_10 = (int32_t)(error_10_state);  // #4082
                            const float lb_1 = (float)(lb_1_state);  // #4083
                            const float lg_1 = (float)(lg_1_state);  // #4084
                            const float lr_1 = (float)(lr_1_state);  // #4085
                            const float r_1 = r_carry + lr_1;  // #2309
                            const float g_1 = g_carry + lg_1;  // #2310
                            b_19_state = b_carry + lb_1;  // #2311 #4086
                            error_11_state = error_10;  // #4087
                            g_2_state = g_1;  // #4088
                            r_2_state = r_1;  // #4089
                        }
                        const float b_19 = (float)(b_19_state);  // #4091
                        const int32_t error_11 = (int32_t)(error_11_state);  // #4092
                        const float g_2 = (float)(g_2_state);  // #4093
                        const float r_2 = (float)(r_2_state);  // #4094
                        const bool cmp_130 = samples == 4;  // #2314
                        float scale_state = 0.0f;  // #4095
                        if (cmp_130) {  // #2317
                            scale_state = 0.25f;  // #4096
                        } else {
                            scale_state = 1.0f;  // #4097
                        }
                        const float scale = (float)(scale_state);  // #4098
                        const float mul_353 = r_2 * scale;  // #2318
                        const float mul_354 = g_2 * scale;  // #2319
                        const int32_t error_12 = 0 | error_11;  // #2321
                        blue_15_state = b_19 * scale;  // #2320 #4099
                        error_13_state = error_12;  // #4100
                        green_15_state = mul_354;  // #4101
                        red_15_state = mul_353;  // #4102
                    } else {
                        blue_15_state = blue;  // #4103
                        error_13_state = 0;  // #4104
                        green_15_state = green;  // #4105
                        red_15_state = red;  // #4106
                    }
                    const float blue_15 = (float)(blue_15_state);  // #4107
                    const int32_t error_13 = (int32_t)(error_13_state);  // #4108
                    const float green_15 = (float)(green_15_state);  // #4109
                    const float red_15 = (float)(red_15_state);  // #4110
                    const int32_t slot_4 = tex_ids.load((tid_1 * 2) + 1);  // #2326 #2327 #2328
                    const bool cmp_131 = slot_4 >= 0;  // #2329
                    float be_1_state = 0.0f;  // #4111
                    int32_t error_26_state = 0;  // #4112
                    float ge_1_state = 0.0f;  // #4113
                    float re_1_state = 0.0f;  // #4114
                    if (cmp_131) {  // #3246
                        const float lod_1 = rho.load(64 + lane_2) / 0.6931471805599453f;  // #2331 #2332 #2333
                        const int32_t index_2 = slot_4 * mip_stride;  // #2334
                        const int64_t last_4 = level_counts.load(slot_4) - 1LL;  // #2336 #2337
                        const float level_1 = min((float)(max((float)(lod_1), (float)(0.0f))), (float)((float)(last_4)));  // #2338 #2339 #2340
                        const int64_t low_1 = (int64_t)(level_1);  // #2341
                        const int64_t high_1 = Min(low_1 + 1LL, last_4);  // #2342 #2343
                        const float weight_1 = level_1 - (float)(low_1);  // #2344 #2345
                        const int64_t lo_1 = index_2 + low_1;  // #2346
                        const int64_t hi_1 = index_2 + high_1;  // #2347
                        const int64_t lo_width_1 = mip_widths.load(lo_1);  // #2349
                        const int64_t lo_height_1 = mip_heights.load(lo_1);  // #2351
                        const int64_t lo_offset_1 = mip_offsets.load(lo_1);  // #2353
                        const int64_t hi_width_1 = mip_widths.load(hi_1);  // #2355
                        const int64_t hi_height_1 = mip_heights.load(hi_1);  // #2357
                        const int64_t hi_offset_1 = mip_offsets.load(hi_1);  // #2359
                        const float r_3 = (float)(0.0f);  // #2360
                        const float g_3 = (float)(0.0f);  // #2361
                        const float b_20 = (float)(0.0f);  // #2362
                        float b_22_state = b_20;  // #4115
                        int32_t error_24_state = 0;  // #4116
                        float g_5_state = g_3;  // #4117
                        float r_5_state = r_3;  // #4118
                        for (int32_t sample_4 = 0; sample_4 < samples; sample_4 += 1) {  // #4575
                            const float b_carry_1 = (float)(b_22_state);  // #4119
                            const int32_t error_carry_1 = (int32_t)(error_24_state);  // #4120
                            const float g_carry_1 = (float)(g_5_state);  // #4121
                            const float r_carry_1 = (float)(r_5_state);  // #4122
                            const float load_61 = coordinates.load((sample_4 * 128) + lane_2);  // #2366 #2367 #2368 #2364
                            const float residual_4 = load_61 - load_61;  // #2369
                            const bool cmp_132 = load_61 > -8388608.0f;  // #2370
                            bool choice_62_state = false;  // #4123
                            if (cmp_132) {  // #2374
                                choice_62_state = load_61 < 8388608.0f;  // #2371 #4124
                            } else {
                                choice_62_state = false;  // #4125
                            }
                            const bool choice_62 = (bool)(choice_62_state);  // #4126
                            float u_3_state = 0.0f;  // #4127
                            if (choice_62) {  // #2386
                                const int32_t i_6 = (int32_t)(load_61);  // #2375
                                const bool cmp_134 = (float)(i_6) > load_61;  // #2376 #2377
                                int32_t i_8_state = 0;  // #4128
                                if (cmp_134) {  // #2381
                                    i_8_state = i_6 - 1;  // #2378 #4129
                                } else {
                                    i_8_state = i_6;  // #4130
                                }
                                const int32_t i_8 = (int32_t)(i_8_state);  // #4131
                                u_3_state = load_61 - (float)(i_8);  // #2382 #2383 #4132
                            } else {
                                u_3_state = residual_4;  // #4133
                            }
                            const float u_3 = (float)(u_3_state);  // #4134
                            const int32_t add_266 = (sample_4 * 2) + 1;  // #2387 #2388
                            const float load_62 = coordinates.load((add_266 * 64) + lane_2);  // #2390 #2391 #2392
                            const float residual_6 = load_62 - load_62;  // #2393
                            const bool cmp_135 = load_62 > -8388608.0f;  // #2394
                            bool choice_63_state = false;  // #4135
                            if (cmp_135) {  // #2398
                                choice_63_state = load_62 < 8388608.0f;  // #2395 #4136
                            } else {
                                choice_63_state = false;  // #4137
                            }
                            const bool choice_63 = (bool)(choice_63_state);  // #4138
                            float v_3_state = 0.0f;  // #4139
                            if (choice_63) {  // #2410
                                const int32_t i_9 = (int32_t)(load_62);  // #2399
                                const bool cmp_137 = (float)(i_9) > load_62;  // #2400 #2401
                                int32_t i_11_state = 0;  // #4140
                                if (cmp_137) {  // #2405
                                    i_11_state = i_9 - 1;  // #2402 #4141
                                } else {
                                    i_11_state = i_9;  // #4142
                                }
                                const int32_t i_11 = (int32_t)(i_11_state);  // #4143
                                v_3_state = load_62 - (float)(i_11);  // #2406 #2407 #4144
                            } else {
                                v_3_state = residual_6;  // #4145
                            }
                            const float v_3 = (float)(v_3_state);  // #4146
                            const float cast_67 = (float)(0.0f);  // #2411
                            const float cast_68 = (float)(0.0f);  // #2412
                            const float cast_69 = (float)(0.0f);  // #2413
                            const bool cmp_138 = lo_width_1 > 0LL;  // #2415
                            bool choice_69_state = false;  // #4147
                            if (cmp_138) {  // #2441
                                const bool cmp_139 = lo_height_1 > 0LL;  // #2416
                                bool choice_68_state = false;  // #4148
                                if (cmp_139) {  // #2438
                                    const bool cmp_140 = lo_width_1 < 8388608LL;  // #2417
                                    bool choice_67_state = false;  // #4149
                                    if (cmp_140) {  // #2435
                                        const bool cmp_141 = lo_height_1 < 8388608LL;  // #2418
                                        bool choice_66_state = false;  // #4150
                                        if (cmp_141) {  // #2432
                                            const bool cmp_142 = lo_offset_1 >= 0LL;  // #2419
                                            bool choice_65_state = false;  // #4151
                                            if (cmp_142) {  // #2429
                                                const bool cmp_143 = (lo_offset_1 + (lo_width_1 * lo_height_1)) <= texels;  // #2420 #2421 #2422
                                                bool choice_64_state = false;  // #4152
                                                if (cmp_143) {  // #2426
                                                    choice_64_state = texels <= 715827882LL;  // #2423 #4153
                                                } else {
                                                    choice_64_state = false;  // #4154
                                                }
                                                choice_65_state = (bool)(choice_64_state);  // #4155 #4156
                                            } else {
                                                choice_65_state = false;  // #4157
                                            }
                                            choice_66_state = (bool)(choice_65_state);  // #4158 #4159
                                        } else {
                                            choice_66_state = false;  // #4160
                                        }
                                        choice_67_state = (bool)(choice_66_state);  // #4161 #4162
                                    } else {
                                        choice_67_state = false;  // #4163
                                    }
                                    choice_68_state = (bool)(choice_67_state);  // #4164 #4165
                                } else {
                                    choice_68_state = false;  // #4166
                                }
                                choice_69_state = (bool)(choice_68_state);  // #4167 #4168
                            } else {
                                choice_69_state = false;  // #4169
                            }
                            const bool choice_69 = (bool)(choice_69_state);  // #4170
                            float blue_22_state = 0.0f;  // #4171
                            int32_t error_17_state = 0;  // #4172
                            float green_22_state = 0.0f;  // #4173
                            float red_22_state = 0.0f;  // #4174
                            if (choice_69) {  // #2811
                                const bool cmp_145 = u_3 >= 0.0f;  // #2442
                                bool choice_72_state = false;  // #4175
                                if (cmp_145) {  // #2454
                                    const bool cmp_146 = u_3 <= 1.0f;  // #2443
                                    bool choice_71_state = false;  // #4176
                                    if (cmp_146) {  // #2451
                                        const bool cmp_147 = v_3 >= 0.0f;  // #2444
                                        bool choice_70_state = false;  // #4177
                                        if (cmp_147) {  // #2448
                                            choice_70_state = v_3 <= 1.0f;  // #2445 #4178
                                        } else {
                                            choice_70_state = false;  // #4179
                                        }
                                        choice_71_state = (bool)(choice_70_state);  // #4180 #4181
                                    } else {
                                        choice_71_state = false;  // #4182
                                    }
                                    choice_72_state = (bool)(choice_71_state);  // #4183 #4184
                                } else {
                                    choice_72_state = false;  // #4185
                                }
                                const bool choice_72 = (bool)(choice_72_state);  // #4186
                                float blue_17_state = 0.0f;  // #4187
                                int32_t error_16_state = 0;  // #4188
                                float green_17_state = 0.0f;  // #4189
                                float red_17_state = 0.0f;  // #4190
                                if (choice_72) {  // #2585
                                    const int32_t w_5 = (int32_t)(lo_width_1);  // #2455
                                    const int32_t h_3 = (int32_t)(lo_height_1);  // #2456
                                    const float x_4 = (u_3 * (float)(w_5)) - 0.5f;  // #2457 #2458 #2459
                                    const float y_4 = (v_3 * (float)(h_3)) - 0.5f;  // #2460 #2461 #2462
                                    const bool cmp_149 = x_4 >= 0.0f;  // #2463
                                    int32_t x0_4_state = 0;  // #4191
                                    if (cmp_149) {  // #2467
                                        x0_4_state = (int32_t)(x_4);  // #2464 #4192
                                    } else {
                                        x0_4_state = -1;  // #4193
                                    }
                                    const int32_t x0_4 = (int32_t)(x0_4_state);  // #4194
                                    const bool cmp_150 = y_4 >= 0.0f;  // #2468
                                    int32_t y0_4_state = 0;  // #4195
                                    if (cmp_150) {  // #2472
                                        y0_4_state = (int32_t)(y_4);  // #2469 #4196
                                    } else {
                                        y0_4_state = -1;  // #4197
                                    }
                                    const int32_t y0_4 = (int32_t)(y0_4_state);  // #4198
                                    const int32_t x1_2 = x0_4 + 1;  // #2473
                                    const int32_t y1_2 = y0_4 + 1;  // #2474
                                    const float ax_4 = x_4 - (float)(x0_4);  // #2475 #2476
                                    const float ay_4 = y_4 - (float)(y0_4);  // #2477 #2478
                                    const bool cmp_151 = x0_4 >= 0;  // #2479
                                    int32_t lx_2_state = 0;  // #4199
                                    if (cmp_151) {  // #2483
                                        lx_2_state = x0_4;  // #4200
                                    } else {
                                        lx_2_state = w_5 - 1;  // #2480 #4201
                                    }
                                    const int32_t lx_2 = (int32_t)(lx_2_state);  // #4202
                                    const bool cmp_152 = x1_2 < w_5;  // #2484
                                    int32_t rx_3_state = 0;  // #4203
                                    if (cmp_152) {  // #2487
                                        rx_3_state = x1_2;  // #4204
                                    } else {
                                        rx_3_state = 0;  // #4205
                                    }
                                    const int32_t rx_3 = (int32_t)(rx_3_state);  // #4206
                                    const bool cmp_153 = y0_4 >= 0;  // #2488
                                    int32_t ly_2_state = 0;  // #4207
                                    if (cmp_153) {  // #2492
                                        ly_2_state = y0_4;  // #4208
                                    } else {
                                        ly_2_state = h_3 - 1;  // #2489 #4209
                                    }
                                    const int32_t ly_2 = (int32_t)(ly_2_state);  // #4210
                                    const bool cmp_154 = y1_2 < h_3;  // #2493
                                    int32_t ry_3_state = 0;  // #4211
                                    if (cmp_154) {  // #2496
                                        ry_3_state = y1_2;  // #4212
                                    } else {
                                        ry_3_state = 0;  // #4213
                                    }
                                    const int32_t ry_3 = (int32_t)(ry_3_state);  // #4214
                                    const int32_t cast_76 = (int32_t)(lo_offset_1);  // #2497
                                    const int32_t row0_2 = cast_76 + (ly_2 * w_5);  // #2498 #2499
                                    const int32_t row1_2 = cast_76 + (ry_3 * w_5);  // #2501 #2502
                                    const int32_t i00_4 = 3 * (row0_2 + lx_2);  // #2503 #2504
                                    const int32_t i01_4 = 3 * (row0_2 + rx_3);  // #2505 #2506
                                    const int32_t i10_4 = 3 * (row1_2 + lx_2);  // #2507 #2508
                                    const int32_t i11_4 = 3 * (row1_2 + rx_3);  // #2509 #2510
                                    const float p00_12 = atlas.load(i00_4);  // #2513
                                    const float p01_12 = atlas.load(i01_4);  // #2516
                                    const float p10_12 = atlas.load(i10_4);  // #2519
                                    const float p11_12 = atlas.load(i11_4);  // #2522
                                    const float red_16 = (((p00_12 * (1.0f - ax_4)) + (p01_12 * ax_4)) * (1.0f - ay_4)) + (((p10_12 * (1.0f - ax_4)) + (p11_12 * ax_4)) * ay_4);  // #2523 #2524 #2525 #2526 #2527 #2528 #2529 #2530 #2531 #2532 #2533 #2534
                                    const float p00_13 = atlas.load(i00_4 + 1);  // #2535 #2537
                                    const float p01_13 = atlas.load(i01_4 + 1);  // #2538 #2540
                                    const float p10_13 = atlas.load(i10_4 + 1);  // #2541 #2543
                                    const float p11_13 = atlas.load(i11_4 + 1);  // #2544 #2546
                                    const float green_16 = (((p00_13 * (1.0f - ax_4)) + (p01_13 * ax_4)) * (1.0f - ay_4)) + (((p10_13 * (1.0f - ax_4)) + (p11_13 * ax_4)) * ay_4);  // #2547 #2548 #2549 #2550 #2551 #2552 #2553 #2554 #2555 #2556 #2557 #2558
                                    const float p00_14 = atlas.load(i00_4 + 2);  // #2559 #2561
                                    const float p01_14 = atlas.load(i01_4 + 2);  // #2562 #2564
                                    const float p10_14 = atlas.load(i10_4 + 2);  // #2565 #2567
                                    const float p11_14 = atlas.load(i11_4 + 2);  // #2568 #2570
                                    blue_17_state = (((p00_14 * (1.0f - ax_4)) + (p01_14 * ax_4)) * (1.0f - ay_4)) + (((p10_14 * (1.0f - ax_4)) + (p11_14 * ax_4)) * ay_4);  // #2571 #2572 #2573 #2574 #2575 #2576 #2577 #2578 #2579 #2580 #2581 #2582 #4215
                                    error_16_state = 0;  // #4216
                                    green_17_state = green_16;  // #4217
                                    red_17_state = red_16;  // #4218
                                } else {
                                    blue_17_state = cast_69;  // #4219
                                    error_16_state = 1;  // #4220
                                    green_17_state = cast_68;  // #4221
                                    red_17_state = cast_67;  // #4222
                                }
                                const float blue_17 = (float)(blue_17_state);  // #4223
                                const int32_t error_16 = (int32_t)(error_16_state);  // #4224
                                const float green_17 = (float)(green_17_state);  // #4225
                                const float red_17 = (float)(red_17_state);  // #4226
                                blue_22_state = blue_17;  // #4227
                                error_17_state = error_16;  // #4228
                                green_22_state = green_17;  // #4229
                                red_22_state = red_17;  // #4230
                            } else {
                                const float red_18 = (float)(0.0f);  // #2586
                                const float green_18 = (float)(0.0f);  // #2587
                                const float blue_18 = (float)(0.0f);  // #2588
                                const bool cmp_155 = u_3 >= 0.0f;  // #2589
                                bool choice_82_state = false;  // #4231
                                if (cmp_155) {  // #2630
                                    const bool cmp_156 = u_3 <= 1.0f;  // #2590
                                    bool choice_81_state = false;  // #4232
                                    if (cmp_156) {  // #2627
                                        const bool cmp_157 = v_3 >= 0.0f;  // #2591
                                        bool choice_80_state = false;  // #4233
                                        if (cmp_157) {  // #2624
                                            const bool cmp_158 = v_3 <= 1.0f;  // #2592
                                            bool choice_79_state = false;  // #4234
                                            if (cmp_158) {  // #2621
                                                const bool cmp_159 = lo_width_1 > 0LL;  // #2593
                                                bool choice_78_state = false;  // #4235
                                                if (cmp_159) {  // #2618
                                                    const bool cmp_160 = lo_height_1 > 0LL;  // #2594
                                                    bool choice_77_state = false;  // #4236
                                                    if (cmp_160) {  // #2615
                                                        const bool cmp_161 = lo_width_1 < 2147483648LL;  // #2595
                                                        bool choice_76_state = false;  // #4237
                                                        if (cmp_161) {  // #2612
                                                            const bool cmp_162 = lo_height_1 < 2147483648LL;  // #2596
                                                            bool choice_75_state = false;  // #4238
                                                            if (cmp_162) {  // #2609
                                                                const bool cmp_163 = (lo_width_1 * lo_height_1) < 2147483648LL;  // #2597 #2598
                                                                bool choice_74_state = false;  // #4239
                                                                if (cmp_163) {  // #2606
                                                                    const bool cmp_164 = lo_offset_1 >= 0LL;  // #2599
                                                                    bool choice_73_state = false;  // #4240
                                                                    if (cmp_164) {  // #2603
                                                                        choice_73_state = lo_offset_1 < texels;  // #2600 #4241
                                                                    } else {
                                                                        choice_73_state = false;  // #4242
                                                                    }
                                                                    choice_74_state = (bool)(choice_73_state);  // #4243 #4244
                                                                } else {
                                                                    choice_74_state = false;  // #4245
                                                                }
                                                                choice_75_state = (bool)(choice_74_state);  // #4246 #4247
                                                            } else {
                                                                choice_75_state = false;  // #4248
                                                            }
                                                            choice_76_state = (bool)(choice_75_state);  // #4249 #4250
                                                        } else {
                                                            choice_76_state = false;  // #4251
                                                        }
                                                        choice_77_state = (bool)(choice_76_state);  // #4252 #4253
                                                    } else {
                                                        choice_77_state = false;  // #4254
                                                    }
                                                    choice_78_state = (bool)(choice_77_state);  // #4255 #4256
                                                } else {
                                                    choice_78_state = false;  // #4257
                                                }
                                                choice_79_state = (bool)(choice_78_state);  // #4258 #4259
                                            } else {
                                                choice_79_state = false;  // #4260
                                            }
                                            choice_80_state = (bool)(choice_79_state);  // #4261 #4262
                                        } else {
                                            choice_80_state = false;  // #4263
                                        }
                                        choice_81_state = (bool)(choice_80_state);  // #4264 #4265
                                    } else {
                                        choice_81_state = false;  // #4266
                                    }
                                    choice_82_state = (bool)(choice_81_state);  // #4267 #4268
                                } else {
                                    choice_82_state = false;  // #4269
                                }
                                const bool choice_82 = (bool)(choice_82_state);  // #4270
                                float blue_21_state = 0.0f;  // #4271
                                float green_21_state = 0.0f;  // #4272
                                int32_t invalid_5_state = 0;  // #4273
                                float red_21_state = 0.0f;  // #4274
                                if (choice_82) {  // #2808
                                    const float x_5 = (u_3 * (float)(lo_width_1)) - 0.5f;  // #2631 #2632 #2633
                                    const float y_5 = (v_3 * (float)(lo_height_1)) - 0.5f;  // #2634 #2635 #2636
                                    const int64_t truncated_8 = (int64_t)(x_5);  // #2637
                                    const bool cmp_166 = (float)(truncated_8) > x_5;  // #2638 #2639
                                    int64_t x0_5_state = 0LL;  // #4275
                                    if (cmp_166) {  // #2643
                                        x0_5_state = truncated_8 - 1LL;  // #2640 #4276
                                    } else {
                                        x0_5_state = truncated_8;  // #4277
                                    }
                                    const int64_t x0_5 = (int64_t)(x0_5_state);  // #4278
                                    const int64_t truncated_10 = (int64_t)(y_5);  // #2644
                                    const bool cmp_167 = (float)(truncated_10) > y_5;  // #2645 #2646
                                    int64_t y0_5_state = 0LL;  // #4279
                                    if (cmp_167) {  // #2650
                                        y0_5_state = truncated_10 - 1LL;  // #2647 #4280
                                    } else {
                                        y0_5_state = truncated_10;  // #4281
                                    }
                                    const int64_t y0_5 = (int64_t)(y0_5_state);  // #4282
                                    const float ax_5 = x_5 - (float)(x0_5);  // #2651 #2652
                                    const float ay_5 = y_5 - (float)(y0_5);  // #2653 #2654
                                    const bool cmp_npuc = x0_5 < 0LL;  // #2658
                                    int64_t xa_2_state = 0LL;  // #4283
                                    if (cmp_npuc) {  // #2667
                                        xa_2_state = x0_5 + lo_width_1;  // #2659 #4284
                                    } else {
                                        const bool cmp_169 = x0_5 >= lo_width_1;  // #2660
                                        int64_t result_35_state = 0LL;  // #4285
                                        if (cmp_169) {  // #2664
                                            result_35_state = x0_5 - lo_width_1;  // #2661 #4286
                                        } else {
                                            result_35_state = x0_5;  // #4287
                                        }
                                        xa_2_state = (int64_t)(result_35_state);  // #4288 #4289
                                    }
                                    const int64_t xa_2 = (int64_t)(xa_2_state);  // #4290
                                    const int64_t add_291 = x0_5 + 1LL;  // #2668
                                    const bool cmp_170 = add_291 < 0LL;  // #2672
                                    int64_t xb_2_state = 0LL;  // #4291
                                    if (cmp_170) {  // #2681
                                        xb_2_state = add_291 + lo_width_1;  // #2673 #4292
                                    } else {
                                        const bool cmp_171 = add_291 >= lo_width_1;  // #2674
                                        int64_t result_39_state = 0LL;  // #4293
                                        if (cmp_171) {  // #2678
                                            result_39_state = add_291 - lo_width_1;  // #2675 #4294
                                        } else {
                                            result_39_state = add_291;  // #4295
                                        }
                                        xb_2_state = (int64_t)(result_39_state);  // #4296 #4297
                                    }
                                    const int64_t xb_2 = (int64_t)(xb_2_state);  // #4298
                                    const bool cmp_172 = y0_5 < 0LL;  // #2685
                                    int64_t ya_2_state = 0LL;  // #4299
                                    if (cmp_172) {  // #2694
                                        ya_2_state = y0_5 + lo_height_1;  // #2686 #4300
                                    } else {
                                        const bool cmp_173 = y0_5 >= lo_height_1;  // #2687
                                        int64_t result_43_state = 0LL;  // #4301
                                        if (cmp_173) {  // #2691
                                            result_43_state = y0_5 - lo_height_1;  // #2688 #4302
                                        } else {
                                            result_43_state = y0_5;  // #4303
                                        }
                                        ya_2_state = (int64_t)(result_43_state);  // #4304 #4305
                                    }
                                    const int64_t ya_2 = (int64_t)(ya_2_state);  // #4306
                                    const int64_t add_292 = y0_5 + 1LL;  // #2695
                                    const bool cmp_174 = add_292 < 0LL;  // #2699
                                    int64_t yb_2_state = 0LL;  // #4307
                                    if (cmp_174) {  // #2708
                                        yb_2_state = add_292 + lo_height_1;  // #2700 #4308
                                    } else {
                                        const bool cmp_175 = add_292 >= lo_height_1;  // #2701
                                        int64_t result_47_state = 0LL;  // #4309
                                        if (cmp_175) {  // #2705
                                            result_47_state = add_292 - lo_height_1;  // #2702 #4310
                                        } else {
                                            result_47_state = add_292;  // #4311
                                        }
                                        yb_2_state = (int64_t)(result_47_state);  // #4312 #4313
                                    }
                                    const int64_t yb_2 = (int64_t)(yb_2_state);  // #4314
                                    const int64_t last_5 = (lo_offset_1 + (Max(ya_2, yb_2) * lo_width_1)) + Max(xa_2, xb_2);  // #2709 #2710 #2711 #2712 #2713
                                    const bool cmp_176 = last_5 < texels;  // #2714
                                    float blue_20_state = 0.0f;  // #4315
                                    float green_20_state = 0.0f;  // #4316
                                    int32_t invalid_4_state = 0;  // #4317
                                    float red_20_state = 0.0f;  // #4318
                                    if (cmp_176) {  // #2805
                                        const int64_t add_294 = lo_offset_1 + (ya_2 * lo_width_1);  // #2715 #2716
                                        const int64_t i00_5 = 3LL * (add_294 + xa_2);  // #2717 #2718
                                        const int64_t i01_5 = 3LL * (add_294 + xb_2);  // #2721 #2722
                                        const int64_t add_298 = lo_offset_1 + (yb_2 * lo_width_1);  // #2723 #2724
                                        const int64_t i10_5 = 3LL * (add_298 + xa_2);  // #2725 #2726
                                        const int64_t i11_5 = 3LL * (add_298 + xb_2);  // #2729 #2730
                                        const float p00_15 = atlas.load(i00_5);  // #2733
                                        const float p01_15 = atlas.load(i01_5);  // #2736
                                        const float p10_15 = atlas.load(i10_5);  // #2739
                                        const float p11_15 = atlas.load(i11_5);  // #2742
                                        const float red_19 = (((p00_15 * (1.0f - ax_5)) + (p01_15 * ax_5)) * (1.0f - ay_5)) + (((p10_15 * (1.0f - ax_5)) + (p11_15 * ax_5)) * ay_5);  // #2743 #2744 #2745 #2746 #2747 #2748 #2749 #2750 #2751 #2752 #2753 #2754
                                        const float p00_16 = atlas.load(i00_5 + 1LL);  // #2755 #2757
                                        const float p01_16 = atlas.load(i01_5 + 1LL);  // #2758 #2760
                                        const float p10_16 = atlas.load(i10_5 + 1LL);  // #2761 #2763
                                        const float p11_16 = atlas.load(i11_5 + 1LL);  // #2764 #2766
                                        const float green_19 = (((p00_16 * (1.0f - ax_5)) + (p01_16 * ax_5)) * (1.0f - ay_5)) + (((p10_16 * (1.0f - ax_5)) + (p11_16 * ax_5)) * ay_5);  // #2767 #2768 #2769 #2770 #2771 #2772 #2773 #2774 #2775 #2776 #2777 #2778
                                        const float p00_17 = atlas.load(i00_5 + 2LL);  // #2779 #2781
                                        const float p01_17 = atlas.load(i01_5 + 2LL);  // #2782 #2784
                                        const float p10_17 = atlas.load(i10_5 + 2LL);  // #2785 #2787
                                        const float p11_17 = atlas.load(i11_5 + 2LL);  // #2788 #2790
                                        blue_20_state = (((p00_17 * (1.0f - ax_5)) + (p01_17 * ax_5)) * (1.0f - ay_5)) + (((p10_17 * (1.0f - ax_5)) + (p11_17 * ax_5)) * ay_5);  // #2791 #2792 #2793 #2794 #2795 #2796 #2797 #2798 #2799 #2800 #2801 #2802 #4319
                                        green_20_state = green_19;  // #4320
                                        invalid_4_state = 0;  // #4321
                                        red_20_state = red_19;  // #4322
                                    } else {
                                        blue_20_state = blue_18;  // #4323
                                        green_20_state = green_18;  // #4324
                                        invalid_4_state = 1;  // #4325
                                        red_20_state = red_18;  // #4326
                                    }
                                    const float blue_20 = (float)(blue_20_state);  // #4327
                                    const float green_20 = (float)(green_20_state);  // #4328
                                    const int32_t invalid_4 = (int32_t)(invalid_4_state);  // #4329
                                    const float red_20 = (float)(red_20_state);  // #4330
                                    blue_21_state = blue_20;  // #4331
                                    green_21_state = green_20;  // #4332
                                    invalid_5_state = invalid_4;  // #4333
                                    red_21_state = red_20;  // #4334
                                } else {
                                    blue_21_state = blue_18;  // #4335
                                    green_21_state = green_18;  // #4336
                                    invalid_5_state = 1;  // #4337
                                    red_21_state = red_18;  // #4338
                                }
                                const float blue_21 = (float)(blue_21_state);  // #4339
                                const float green_21 = (float)(green_21_state);  // #4340
                                const int32_t invalid_5 = (int32_t)(invalid_5_state);  // #4341
                                const float red_21 = (float)(red_21_state);  // #4342
                                blue_22_state = blue_21;  // #4343
                                error_17_state = invalid_5;  // #4344
                                green_22_state = green_21;  // #4345
                                red_22_state = red_21;  // #4346
                            }
                            const float blue_22 = (float)(blue_22_state);  // #4347
                            const int32_t error_17 = (int32_t)(error_17_state);  // #4348
                            const float green_22 = (float)(green_22_state);  // #4349
                            const float red_22 = (float)(red_22_state);  // #4350
                            const int32_t error_18 = error_carry_1 | error_17;  // #2812
                            const bool cmp_177 = weight_1 != 0.0f;  // #2813
                            int32_t error_23_state = 0;  // #4351
                            float lb_3_state = 0.0f;  // #4352
                            float lg_3_state = 0.0f;  // #4353
                            float lr_3_state = 0.0f;  // #4354
                            if (cmp_177) {  // #3230
                                const float cast_84 = (float)(0.0f);  // #2814
                                const float cast_85 = (float)(0.0f);  // #2815
                                const float cast_86 = (float)(0.0f);  // #2816
                                const bool cmp_178 = hi_width_1 > 0LL;  // #2818
                                bool choice_88_state = false;  // #4355
                                if (cmp_178) {  // #2844
                                    const bool cmp_179 = hi_height_1 > 0LL;  // #2819
                                    bool choice_87_state = false;  // #4356
                                    if (cmp_179) {  // #2841
                                        const bool cmp_180 = hi_width_1 < 8388608LL;  // #2820
                                        bool choice_86_state = false;  // #4357
                                        if (cmp_180) {  // #2838
                                            const bool cmp_181 = hi_height_1 < 8388608LL;  // #2821
                                            bool choice_85_state = false;  // #4358
                                            if (cmp_181) {  // #2835
                                                const bool cmp_182 = hi_offset_1 >= 0LL;  // #2822
                                                bool choice_84_state = false;  // #4359
                                                if (cmp_182) {  // #2832
                                                    const bool cmp_183 = (hi_offset_1 + (hi_width_1 * hi_height_1)) <= texels;  // #2823 #2824 #2825
                                                    bool choice_83_state = false;  // #4360
                                                    if (cmp_183) {  // #2829
                                                        choice_83_state = texels <= 715827882LL;  // #2826 #4361
                                                    } else {
                                                        choice_83_state = false;  // #4362
                                                    }
                                                    choice_84_state = (bool)(choice_83_state);  // #4363 #4364
                                                } else {
                                                    choice_84_state = false;  // #4365
                                                }
                                                choice_85_state = (bool)(choice_84_state);  // #4366 #4367
                                            } else {
                                                choice_85_state = false;  // #4368
                                            }
                                            choice_86_state = (bool)(choice_85_state);  // #4369 #4370
                                        } else {
                                            choice_86_state = false;  // #4371
                                        }
                                        choice_87_state = (bool)(choice_86_state);  // #4372 #4373
                                    } else {
                                        choice_87_state = false;  // #4374
                                    }
                                    choice_88_state = (bool)(choice_87_state);  // #4375 #4376
                                } else {
                                    choice_88_state = false;  // #4377
                                }
                                const bool choice_88 = (bool)(choice_88_state);  // #4378
                                float blue_29_state = 0.0f;  // #4379
                                int32_t error_21_state = 0;  // #4380
                                float green_29_state = 0.0f;  // #4381
                                float red_29_state = 0.0f;  // #4382
                                if (choice_88) {  // #3214
                                    const bool cmp_185 = u_3 >= 0.0f;  // #2845
                                    bool choice_91_state = false;  // #4383
                                    if (cmp_185) {  // #2857
                                        const bool cmp_186 = u_3 <= 1.0f;  // #2846
                                        bool choice_90_state = false;  // #4384
                                        if (cmp_186) {  // #2854
                                            const bool cmp_187 = v_3 >= 0.0f;  // #2847
                                            bool choice_89_state = false;  // #4385
                                            if (cmp_187) {  // #2851
                                                choice_89_state = v_3 <= 1.0f;  // #2848 #4386
                                            } else {
                                                choice_89_state = false;  // #4387
                                            }
                                            choice_90_state = (bool)(choice_89_state);  // #4388 #4389
                                        } else {
                                            choice_90_state = false;  // #4390
                                        }
                                        choice_91_state = (bool)(choice_90_state);  // #4391 #4392
                                    } else {
                                        choice_91_state = false;  // #4393
                                    }
                                    const bool choice_91 = (bool)(choice_91_state);  // #4394
                                    float blue_24_state = 0.0f;  // #4395
                                    int32_t error_20_state = 0;  // #4396
                                    float green_24_state = 0.0f;  // #4397
                                    float red_24_state = 0.0f;  // #4398
                                    if (choice_91) {  // #2988
                                        const int32_t w_6 = (int32_t)(hi_width_1);  // #2858
                                        const int32_t h_4 = (int32_t)(hi_height_1);  // #2859
                                        const float x_6 = (u_3 * (float)(w_6)) - 0.5f;  // #2860 #2861 #2862
                                        const float y_6 = (v_3 * (float)(h_4)) - 0.5f;  // #2863 #2864 #2865
                                        const bool cmp_189 = x_6 >= 0.0f;  // #2866
                                        int32_t x0_6_state = 0;  // #4399
                                        if (cmp_189) {  // #2870
                                            x0_6_state = (int32_t)(x_6);  // #2867 #4400
                                        } else {
                                            x0_6_state = -1;  // #4401
                                        }
                                        const int32_t x0_6 = (int32_t)(x0_6_state);  // #4402
                                        const bool cmp_190 = y_6 >= 0.0f;  // #2871
                                        int32_t y0_6_state = 0;  // #4403
                                        if (cmp_190) {  // #2875
                                            y0_6_state = (int32_t)(y_6);  // #2872 #4404
                                        } else {
                                            y0_6_state = -1;  // #4405
                                        }
                                        const int32_t y0_6 = (int32_t)(y0_6_state);  // #4406
                                        const int32_t x1_3 = x0_6 + 1;  // #2876
                                        const int32_t y1_3 = y0_6 + 1;  // #2877
                                        const float ax_6 = x_6 - (float)(x0_6);  // #2878 #2879
                                        const float ay_6 = y_6 - (float)(y0_6);  // #2880 #2881
                                        const bool cmp_191 = x0_6 >= 0;  // #2882
                                        int32_t lx_3_state = 0;  // #4407
                                        if (cmp_191) {  // #2886
                                            lx_3_state = x0_6;  // #4408
                                        } else {
                                            lx_3_state = w_6 - 1;  // #2883 #4409
                                        }
                                        const int32_t lx_3 = (int32_t)(lx_3_state);  // #4410
                                        const bool cmp_192 = x1_3 < w_6;  // #2887
                                        int32_t rx_4_state = 0;  // #4411
                                        if (cmp_192) {  // #2890
                                            rx_4_state = x1_3;  // #4412
                                        } else {
                                            rx_4_state = 0;  // #4413
                                        }
                                        const int32_t rx_4 = (int32_t)(rx_4_state);  // #4414
                                        const bool cmp_193 = y0_6 >= 0;  // #2891
                                        int32_t ly_3_state = 0;  // #4415
                                        if (cmp_193) {  // #2895
                                            ly_3_state = y0_6;  // #4416
                                        } else {
                                            ly_3_state = h_4 - 1;  // #2892 #4417
                                        }
                                        const int32_t ly_3 = (int32_t)(ly_3_state);  // #4418
                                        const bool cmp_194 = y1_3 < h_4;  // #2896
                                        int32_t ry_4_state = 0;  // #4419
                                        if (cmp_194) {  // #2899
                                            ry_4_state = y1_3;  // #4420
                                        } else {
                                            ry_4_state = 0;  // #4421
                                        }
                                        const int32_t ry_4 = (int32_t)(ry_4_state);  // #4422
                                        const int32_t cast_93 = (int32_t)(hi_offset_1);  // #2900
                                        const int32_t row0_3 = cast_93 + (ly_3 * w_6);  // #2901 #2902
                                        const int32_t row1_3 = cast_93 + (ry_4 * w_6);  // #2904 #2905
                                        const int32_t i00_6 = 3 * (row0_3 + lx_3);  // #2906 #2907
                                        const int32_t i01_6 = 3 * (row0_3 + rx_4);  // #2908 #2909
                                        const int32_t i10_6 = 3 * (row1_3 + lx_3);  // #2910 #2911
                                        const int32_t i11_6 = 3 * (row1_3 + rx_4);  // #2912 #2913
                                        const float p00_18 = atlas.load(i00_6);  // #2916
                                        const float p01_18 = atlas.load(i01_6);  // #2919
                                        const float p10_18 = atlas.load(i10_6);  // #2922
                                        const float p11_18 = atlas.load(i11_6);  // #2925
                                        const float red_23 = (((p00_18 * (1.0f - ax_6)) + (p01_18 * ax_6)) * (1.0f - ay_6)) + (((p10_18 * (1.0f - ax_6)) + (p11_18 * ax_6)) * ay_6);  // #2926 #2927 #2928 #2929 #2930 #2931 #2932 #2933 #2934 #2935 #2936 #2937
                                        const float p00_19 = atlas.load(i00_6 + 1);  // #2938 #2940
                                        const float p01_19 = atlas.load(i01_6 + 1);  // #2941 #2943
                                        const float p10_19 = atlas.load(i10_6 + 1);  // #2944 #2946
                                        const float p11_19 = atlas.load(i11_6 + 1);  // #2947 #2949
                                        const float green_23 = (((p00_19 * (1.0f - ax_6)) + (p01_19 * ax_6)) * (1.0f - ay_6)) + (((p10_19 * (1.0f - ax_6)) + (p11_19 * ax_6)) * ay_6);  // #2950 #2951 #2952 #2953 #2954 #2955 #2956 #2957 #2958 #2959 #2960 #2961
                                        const float p00_20 = atlas.load(i00_6 + 2);  // #2962 #2964
                                        const float p01_20 = atlas.load(i01_6 + 2);  // #2965 #2967
                                        const float p10_20 = atlas.load(i10_6 + 2);  // #2968 #2970
                                        const float p11_20 = atlas.load(i11_6 + 2);  // #2971 #2973
                                        blue_24_state = (((p00_20 * (1.0f - ax_6)) + (p01_20 * ax_6)) * (1.0f - ay_6)) + (((p10_20 * (1.0f - ax_6)) + (p11_20 * ax_6)) * ay_6);  // #2974 #2975 #2976 #2977 #2978 #2979 #2980 #2981 #2982 #2983 #2984 #2985 #4423
                                        error_20_state = 0;  // #4424
                                        green_24_state = green_23;  // #4425
                                        red_24_state = red_23;  // #4426
                                    } else {
                                        blue_24_state = cast_86;  // #4427
                                        error_20_state = 1;  // #4428
                                        green_24_state = cast_85;  // #4429
                                        red_24_state = cast_84;  // #4430
                                    }
                                    const float blue_24 = (float)(blue_24_state);  // #4431
                                    const int32_t error_20 = (int32_t)(error_20_state);  // #4432
                                    const float green_24 = (float)(green_24_state);  // #4433
                                    const float red_24 = (float)(red_24_state);  // #4434
                                    blue_29_state = blue_24;  // #4435
                                    error_21_state = error_20;  // #4436
                                    green_29_state = green_24;  // #4437
                                    red_29_state = red_24;  // #4438
                                } else {
                                    const float red_25 = (float)(0.0f);  // #2989
                                    const float green_25 = (float)(0.0f);  // #2990
                                    const float blue_25 = (float)(0.0f);  // #2991
                                    const bool cmp_195 = u_3 >= 0.0f;  // #2992
                                    bool choice_101_state = false;  // #4439
                                    if (cmp_195) {  // #3033
                                        const bool cmp_196 = u_3 <= 1.0f;  // #2993
                                        bool choice_100_state = false;  // #4440
                                        if (cmp_196) {  // #3030
                                            const bool cmp_197 = v_3 >= 0.0f;  // #2994
                                            bool choice_99_state = false;  // #4441
                                            if (cmp_197) {  // #3027
                                                const bool cmp_198 = v_3 <= 1.0f;  // #2995
                                                bool choice_98_state = false;  // #4442
                                                if (cmp_198) {  // #3024
                                                    const bool cmp_199 = hi_width_1 > 0LL;  // #2996
                                                    bool choice_97_state = false;  // #4443
                                                    if (cmp_199) {  // #3021
                                                        const bool cmp_200 = hi_height_1 > 0LL;  // #2997
                                                        bool choice_96_state = false;  // #4444
                                                        if (cmp_200) {  // #3018
                                                            const bool cmp_201 = hi_width_1 < 2147483648LL;  // #2998
                                                            bool choice_95_state = false;  // #4445
                                                            if (cmp_201) {  // #3015
                                                                const bool cmp_202 = hi_height_1 < 2147483648LL;  // #2999
                                                                bool choice_94_state = false;  // #4446
                                                                if (cmp_202) {  // #3012
                                                                    const bool cmp_203 = (hi_width_1 * hi_height_1) < 2147483648LL;  // #3000 #3001
                                                                    bool choice_93_state = false;  // #4447
                                                                    if (cmp_203) {  // #3009
                                                                        const bool cmp_204 = hi_offset_1 >= 0LL;  // #3002
                                                                        bool choice_92_state = false;  // #4448
                                                                        if (cmp_204) {  // #3006
                                                                            choice_92_state = hi_offset_1 < texels;  // #3003 #4449
                                                                        } else {
                                                                            choice_92_state = false;  // #4450
                                                                        }
                                                                        choice_93_state = (bool)(choice_92_state);  // #4451 #4452
                                                                    } else {
                                                                        choice_93_state = false;  // #4453
                                                                    }
                                                                    choice_94_state = (bool)(choice_93_state);  // #4454 #4455
                                                                } else {
                                                                    choice_94_state = false;  // #4456
                                                                }
                                                                choice_95_state = (bool)(choice_94_state);  // #4457 #4458
                                                            } else {
                                                                choice_95_state = false;  // #4459
                                                            }
                                                            choice_96_state = (bool)(choice_95_state);  // #4460 #4461
                                                        } else {
                                                            choice_96_state = false;  // #4462
                                                        }
                                                        choice_97_state = (bool)(choice_96_state);  // #4463 #4464
                                                    } else {
                                                        choice_97_state = false;  // #4465
                                                    }
                                                    choice_98_state = (bool)(choice_97_state);  // #4466 #4467
                                                } else {
                                                    choice_98_state = false;  // #4468
                                                }
                                                choice_99_state = (bool)(choice_98_state);  // #4469 #4470
                                            } else {
                                                choice_99_state = false;  // #4471
                                            }
                                            choice_100_state = (bool)(choice_99_state);  // #4472 #4473
                                        } else {
                                            choice_100_state = false;  // #4474
                                        }
                                        choice_101_state = (bool)(choice_100_state);  // #4475 #4476
                                    } else {
                                        choice_101_state = false;  // #4477
                                    }
                                    const bool choice_101 = (bool)(choice_101_state);  // #4478
                                    float blue_28_state = 0.0f;  // #4479
                                    float green_28_state = 0.0f;  // #4480
                                    int32_t invalid_7_state = 0;  // #4481
                                    float red_28_state = 0.0f;  // #4482
                                    if (choice_101) {  // #3211
                                        const float x_7 = (u_3 * (float)(hi_width_1)) - 0.5f;  // #3034 #3035 #3036
                                        const float y_7 = (v_3 * (float)(hi_height_1)) - 0.5f;  // #3037 #3038 #3039
                                        const int64_t truncated_12 = (int64_t)(x_7);  // #3040
                                        const bool cmp_206 = (float)(truncated_12) > x_7;  // #3041 #3042
                                        int64_t x0_7_state = 0LL;  // #4483
                                        if (cmp_206) {  // #3046
                                            x0_7_state = truncated_12 - 1LL;  // #3043 #4484
                                        } else {
                                            x0_7_state = truncated_12;  // #4485
                                        }
                                        const int64_t x0_7 = (int64_t)(x0_7_state);  // #4486
                                        const int64_t truncated_14 = (int64_t)(y_7);  // #3047
                                        const bool cmp_207 = (float)(truncated_14) > y_7;  // #3048 #3049
                                        int64_t y0_7_state = 0LL;  // #4487
                                        if (cmp_207) {  // #3053
                                            y0_7_state = truncated_14 - 1LL;  // #3050 #4488
                                        } else {
                                            y0_7_state = truncated_14;  // #4489
                                        }
                                        const int64_t y0_7 = (int64_t)(y0_7_state);  // #4490
                                        const float ax_7 = x_7 - (float)(x0_7);  // #3054 #3055
                                        const float ay_7 = y_7 - (float)(y0_7);  // #3056 #3057
                                        const bool cmp_208 = x0_7 < 0LL;  // #3061
                                        int64_t xa_3_state = 0LL;  // #4491
                                        if (cmp_208) {  // #3070
                                            xa_3_state = x0_7 + hi_width_1;  // #3062 #4492
                                        } else {
                                            const bool cmp_209 = x0_7 >= hi_width_1;  // #3063
                                            int64_t result_51_state = 0LL;  // #4493
                                            if (cmp_209) {  // #3067
                                                result_51_state = x0_7 - hi_width_1;  // #3064 #4494
                                            } else {
                                                result_51_state = x0_7;  // #4495
                                            }
                                            xa_3_state = (int64_t)(result_51_state);  // #4496 #4497
                                        }
                                        const int64_t xa_3 = (int64_t)(xa_3_state);  // #4498
                                        const int64_t add_343 = x0_7 + 1LL;  // #3071
                                        const bool cmp_210 = add_343 < 0LL;  // #3075
                                        int64_t xb_3_state = 0LL;  // #4499
                                        if (cmp_210) {  // #3084
                                            xb_3_state = add_343 + hi_width_1;  // #3076 #4500
                                        } else {
                                            const bool cmp_211 = add_343 >= hi_width_1;  // #3077
                                            int64_t result_55_state = 0LL;  // #4501
                                            if (cmp_211) {  // #3081
                                                result_55_state = add_343 - hi_width_1;  // #3078 #4502
                                            } else {
                                                result_55_state = add_343;  // #4503
                                            }
                                            xb_3_state = (int64_t)(result_55_state);  // #4504 #4505
                                        }
                                        const int64_t xb_3 = (int64_t)(xb_3_state);  // #4506
                                        const bool cmp_212 = y0_7 < 0LL;  // #3088
                                        int64_t ya_3_state = 0LL;  // #4507
                                        if (cmp_212) {  // #3097
                                            ya_3_state = y0_7 + hi_height_1;  // #3089 #4508
                                        } else {
                                            const bool cmp_213 = y0_7 >= hi_height_1;  // #3090
                                            int64_t result_59_state = 0LL;  // #4509
                                            if (cmp_213) {  // #3094
                                                result_59_state = y0_7 - hi_height_1;  // #3091 #4510
                                            } else {
                                                result_59_state = y0_7;  // #4511
                                            }
                                            ya_3_state = (int64_t)(result_59_state);  // #4512 #4513
                                        }
                                        const int64_t ya_3 = (int64_t)(ya_3_state);  // #4514
                                        const int64_t add_344 = y0_7 + 1LL;  // #3098
                                        const bool cmp_214 = add_344 < 0LL;  // #3102
                                        int64_t yb_3_state = 0LL;  // #4515
                                        if (cmp_214) {  // #3111
                                            yb_3_state = add_344 + hi_height_1;  // #3103 #4516
                                        } else {
                                            const bool cmp_215 = add_344 >= hi_height_1;  // #3104
                                            int64_t result_63_state = 0LL;  // #4517
                                            if (cmp_215) {  // #3108
                                                result_63_state = add_344 - hi_height_1;  // #3105 #4518
                                            } else {
                                                result_63_state = add_344;  // #4519
                                            }
                                            yb_3_state = (int64_t)(result_63_state);  // #4520 #4521
                                        }
                                        const int64_t yb_3 = (int64_t)(yb_3_state);  // #4522
                                        const int64_t last_6 = (hi_offset_1 + (Max(ya_3, yb_3) * hi_width_1)) + Max(xa_3, xb_3);  // #3112 #3113 #3114 #3115 #3116
                                        const bool cmp_216 = last_6 < texels;  // #3117
                                        float blue_27_state = 0.0f;  // #4523
                                        float green_27_state = 0.0f;  // #4524
                                        int32_t invalid_6_state = 0;  // #4525
                                        float red_27_state = 0.0f;  // #4526
                                        if (cmp_216) {  // #3208
                                            const int64_t add_346 = hi_offset_1 + (ya_3 * hi_width_1);  // #3118 #3119
                                            const int64_t i00_7 = 3LL * (add_346 + xa_3);  // #3120 #3121
                                            const int64_t i01_7 = 3LL * (add_346 + xb_3);  // #3124 #3125
                                            const int64_t add_350 = hi_offset_1 + (yb_3 * hi_width_1);  // #3126 #3127
                                            const int64_t i10_7 = 3LL * (add_350 + xa_3);  // #3128 #3129
                                            const int64_t i11_7 = 3LL * (add_350 + xb_3);  // #3132 #3133
                                            const float p00_21 = atlas.load(i00_7);  // #3136
                                            const float p01_21 = atlas.load(i01_7);  // #3139
                                            const float p10_21 = atlas.load(i10_7);  // #3142
                                            const float p11_21 = atlas.load(i11_7);  // #3145
                                            const float red_26 = (((p00_21 * (1.0f - ax_7)) + (p01_21 * ax_7)) * (1.0f - ay_7)) + (((p10_21 * (1.0f - ax_7)) + (p11_21 * ax_7)) * ay_7);  // #3146 #3147 #3148 #3149 #3150 #3151 #3152 #3153 #3154 #3155 #3156 #3157
                                            const float p00_22 = atlas.load(i00_7 + 1LL);  // #3158 #3160
                                            const float p01_22 = atlas.load(i01_7 + 1LL);  // #3161 #3163
                                            const float p10_22 = atlas.load(i10_7 + 1LL);  // #3164 #3166
                                            const float p11_22 = atlas.load(i11_7 + 1LL);  // #3167 #3169
                                            const float green_26 = (((p00_22 * (1.0f - ax_7)) + (p01_22 * ax_7)) * (1.0f - ay_7)) + (((p10_22 * (1.0f - ax_7)) + (p11_22 * ax_7)) * ay_7);  // #3170 #3171 #3172 #3173 #3174 #3175 #3176 #3177 #3178 #3179 #3180 #3181
                                            const float p00_23 = atlas.load(i00_7 + 2LL);  // #3182 #3184
                                            const float p01_23 = atlas.load(i01_7 + 2LL);  // #3185 #3187
                                            const float p10_23 = atlas.load(i10_7 + 2LL);  // #3188 #3190
                                            const float p11_23 = atlas.load(i11_7 + 2LL);  // #3191 #3193
                                            blue_27_state = (((p00_23 * (1.0f - ax_7)) + (p01_23 * ax_7)) * (1.0f - ay_7)) + (((p10_23 * (1.0f - ax_7)) + (p11_23 * ax_7)) * ay_7);  // #3194 #3195 #3196 #3197 #3198 #3199 #3200 #3201 #3202 #3203 #3204 #3205 #4527
                                            green_27_state = green_26;  // #4528
                                            invalid_6_state = 0;  // #4529
                                            red_27_state = red_26;  // #4530
                                        } else {
                                            blue_27_state = blue_25;  // #4531
                                            green_27_state = green_25;  // #4532
                                            invalid_6_state = 1;  // #4533
                                            red_27_state = red_25;  // #4534
                                        }
                                        const float blue_27 = (float)(blue_27_state);  // #4535
                                        const float green_27 = (float)(green_27_state);  // #4536
                                        const int32_t invalid_6 = (int32_t)(invalid_6_state);  // #4537
                                        const float red_27 = (float)(red_27_state);  // #4538
                                        blue_28_state = blue_27;  // #4539
                                        green_28_state = green_27;  // #4540
                                        invalid_7_state = invalid_6;  // #4541
                                        red_28_state = red_27;  // #4542
                                    } else {
                                        blue_28_state = blue_25;  // #4543
                                        green_28_state = green_25;  // #4544
                                        invalid_7_state = 1;  // #4545
                                        red_28_state = red_25;  // #4546
                                    }
                                    const float blue_28 = (float)(blue_28_state);  // #4547
                                    const float green_28 = (float)(green_28_state);  // #4548
                                    const int32_t invalid_7 = (int32_t)(invalid_7_state);  // #4549
                                    const float red_28 = (float)(red_28_state);  // #4550
                                    blue_29_state = blue_28;  // #4551
                                    error_21_state = invalid_7;  // #4552
                                    green_29_state = green_28;  // #4553
                                    red_29_state = red_28;  // #4554
                                }
                                const float blue_29 = (float)(blue_29_state);  // #4555
                                const int32_t error_21 = (int32_t)(error_21_state);  // #4556
                                const float green_29 = (float)(green_29_state);  // #4557
                                const float red_29 = (float)(red_29_state);  // #4558
                                const int32_t error_22 = error_18 | error_21;  // #3215
                                const float lr_2 = (red_22 * (1.0f - weight_1)) + (red_29 * weight_1);  // #3216 #3217 #3218 #3219
                                const float lg_2 = (green_22 * (1.0f - weight_1)) + (green_29 * weight_1);  // #3220 #3221 #3222 #3223
                                const float lb_2 = (blue_22 * (1.0f - weight_1)) + (blue_29 * weight_1);  // #3224 #3225 #3226 #3227
                                error_23_state = error_22;  // #4559
                                lb_3_state = lb_2;  // #4560
                                lg_3_state = lg_2;  // #4561
                                lr_3_state = lr_2;  // #4562
                            } else {
                                error_23_state = error_18;  // #4563
                                lb_3_state = blue_22;  // #4564
                                lg_3_state = green_22;  // #4565
                                lr_3_state = red_22;  // #4566
                            }
                            const int32_t error_23 = (int32_t)(error_23_state);  // #4567
                            const float lb_3 = (float)(lb_3_state);  // #4568
                            const float lg_3 = (float)(lg_3_state);  // #4569
                            const float lr_3 = (float)(lr_3_state);  // #4570
                            const float r_4 = r_carry_1 + lr_3;  // #3231
                            const float g_4 = g_carry_1 + lg_3;  // #3232
                            b_22_state = b_carry_1 + lb_3;  // #3233 #4571
                            error_24_state = error_23;  // #4572
                            g_5_state = g_4;  // #4573
                            r_5_state = r_4;  // #4574
                        }
                        const float b_22 = (float)(b_22_state);  // #4576
                        const int32_t error_24 = (int32_t)(error_24_state);  // #4577
                        const float g_5 = (float)(g_5_state);  // #4578
                        const float r_5 = (float)(r_5_state);  // #4579
                        const bool cmp_217 = samples == 4;  // #3236
                        float scale_1_state = 0.0f;  // #4580
                        if (cmp_217) {  // #3239
                            scale_1_state = 0.25f;  // #4581
                        } else {
                            scale_1_state = 1.0f;  // #4582
                        }
                        const float scale_1 = (float)(scale_1_state);  // #4583
                        const float mul_465 = r_5 * scale_1;  // #3240
                        const float mul_466 = g_5 * scale_1;  // #3241
                        const int32_t error_25 = error_13 | error_24;  // #3243
                        be_1_state = b_22 * scale_1;  // #3242 #4584
                        error_26_state = error_25;  // #4585
                        ge_1_state = mul_466;  // #4586
                        re_1_state = mul_465;  // #4587
                    } else {
                        be_1_state = be;  // #4588
                        error_26_state = error_13;  // #4589
                        ge_1_state = ge;  // #4590
                        re_1_state = re;  // #4591
                    }
                    const float be_1 = (float)(be_1_state);  // #4592
                    const int32_t error_26 = (int32_t)(error_26_state);  // #4593
                    const float ge_1 = (float)(ge_1_state);  // #4594
                    const float re_1 = (float)(re_1_state);  // #4595
                    colors.store(lane_2, (float)(red_15 + re_1));  // #3247 #3249
                    colors.store(64 + lane_2, (float)(green_15 + ge_1));  // #3252 #3250 #3253
                    colors.store(128 + lane_2, (float)(blue_15 + be_1));  // #3256 #3254 #3257
                    invalid_texture_2_state = invalid_texture_carry | error_26;  // #3258 #4596
                } else {
                    invalid_texture_2_state = invalid_texture_carry;  // #4597
                }
                invalid_texture_3_state = (int32_t)(invalid_texture_2_state);  // #4598 #4599
            }
            invalid_texture_4_state = (int32_t)(invalid_texture_3_state);  // #4601 #4602
        } else {
            invalid_texture_4_state = 0;  // #4603
        }
        const int32_t invalid_texture_4 = (int32_t)(invalid_texture_4_state);  // #4604
        PipeBarrier<PIPE_ALL>();  // #3267
        const Tensor<float, Position::UB> out = colors;  // #3268
        SetMaskCount();  // #3269
        SetVectorMask(64);  // #3269
        vmaxs(out.ptr(), out.ptr(), (float)(1e-30f), (uint8_t)(1), (uint16_t)1, (uint16_t)1, (uint8_t)0, (uint8_t)0, false, false);  // #3269
        SetMaskNorm();  // #3269
        ResetMask();  // #3269
        PipeBarrier<PIPE_V>();  // #3270
        SetMaskCount();  // #3271
        SetVectorMask(64);  // #3271
        vmins(out.ptr(), out.ptr(), (float)(1.0f), (uint8_t)(1), (uint16_t)1, (uint16_t)1, (uint8_t)0, (uint8_t)0, false, false);  // #3271
        SetMaskNorm();  // #3271
        ResetMask();  // #3271
        PipeBarrier<PIPE_V>();  // #3272
        SetMaskCount();  // #3273
        SetVectorMask(64);  // #3273
        vln(out.ptr(), out.ptr(), (uint8_t)(1), (uint16_t)1, (uint16_t)1, (uint8_t)0, (uint8_t)0);  // #3273
        SetMaskNorm();  // #3273
        ResetMask();  // #3273
        PipeBarrier<PIPE_V>();  // #3274
        SetMaskCount();  // #3275
        SetVectorMask(64);  // #3275
        vmuls(out.ptr(), out.ptr(), (float)(0.45454545454545453f), (uint8_t)(1), (uint16_t)1, (uint16_t)1, (uint16_t)0, (uint16_t)0);  // #3275
        SetMaskNorm();  // #3275
        ResetMask();  // #3275
        PipeBarrier<PIPE_V>();  // #3276
        SetMaskCount();  // #3277
        SetVectorMask(64);  // #3277
        vexp(out.ptr(), out.ptr(), (uint8_t)(1), (uint16_t)1, (uint16_t)1, (uint8_t)0, (uint8_t)0);  // #3277
        SetMaskNorm();  // #3277
        ResetMask();  // #3277
        PipeBarrier<PIPE_V>();  // #3278
        SetMaskCount();  // #3279
        SetVectorMask(64);  // #3279
        vmuls(out.ptr(), out.ptr(), (float)(255.0f), (uint8_t)(1), (uint16_t)1, (uint16_t)1, (uint16_t)0, (uint16_t)0);  // #3279
        SetMaskNorm();  // #3279
        ResetMask();  // #3279
        PipeBarrier<PIPE_V>();  // #3280
        const Tensor<float, Position::UB> view_176 = colors[192];  // #3281
        SetMaskCount();  // #3282
        SetVectorMask(64);  // #3282
        vmul(out.ptr(), out.ptr(), view_176.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #3282
        SetMaskNorm();  // #3282
        ResetMask();  // #3282
        PipeBarrier<PIPE_V>();  // #3283
        const Tensor<float, Position::UB> out_1 = colors[64];  // #3284
        SetMaskCount();  // #3285
        SetVectorMask(64);  // #3285
        vmaxs(out_1.ptr(), out_1.ptr(), (float)(1e-30f), (uint8_t)(1), (uint16_t)1, (uint16_t)1, (uint8_t)0, (uint8_t)0, false, false);  // #3285
        SetMaskNorm();  // #3285
        ResetMask();  // #3285
        PipeBarrier<PIPE_V>();  // #3286
        SetMaskCount();  // #3287
        SetVectorMask(64);  // #3287
        vmins(out_1.ptr(), out_1.ptr(), (float)(1.0f), (uint8_t)(1), (uint16_t)1, (uint16_t)1, (uint8_t)0, (uint8_t)0, false, false);  // #3287
        SetMaskNorm();  // #3287
        ResetMask();  // #3287
        PipeBarrier<PIPE_V>();  // #3288
        SetMaskCount();  // #3289
        SetVectorMask(64);  // #3289
        vln(out_1.ptr(), out_1.ptr(), (uint8_t)(1), (uint16_t)1, (uint16_t)1, (uint8_t)0, (uint8_t)0);  // #3289
        SetMaskNorm();  // #3289
        ResetMask();  // #3289
        PipeBarrier<PIPE_V>();  // #3290
        SetMaskCount();  // #3291
        SetVectorMask(64);  // #3291
        vmuls(out_1.ptr(), out_1.ptr(), (float)(0.45454545454545453f), (uint8_t)(1), (uint16_t)1, (uint16_t)1, (uint16_t)0, (uint16_t)0);  // #3291
        SetMaskNorm();  // #3291
        ResetMask();  // #3291
        PipeBarrier<PIPE_V>();  // #3292
        SetMaskCount();  // #3293
        SetVectorMask(64);  // #3293
        vexp(out_1.ptr(), out_1.ptr(), (uint8_t)(1), (uint16_t)1, (uint16_t)1, (uint8_t)0, (uint8_t)0);  // #3293
        SetMaskNorm();  // #3293
        ResetMask();  // #3293
        PipeBarrier<PIPE_V>();  // #3294
        SetMaskCount();  // #3295
        SetVectorMask(64);  // #3295
        vmuls(out_1.ptr(), out_1.ptr(), (float)(255.0f), (uint8_t)(1), (uint16_t)1, (uint16_t)1, (uint16_t)0, (uint16_t)0);  // #3295
        SetMaskNorm();  // #3295
        ResetMask();  // #3295
        PipeBarrier<PIPE_V>();  // #3296
        const Tensor<float, Position::UB> view_177 = colors[192];  // #3297
        SetMaskCount();  // #3298
        SetVectorMask(64);  // #3298
        vmul(out_1.ptr(), out_1.ptr(), view_177.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #3298
        SetMaskNorm();  // #3298
        ResetMask();  // #3298
        PipeBarrier<PIPE_V>();  // #3299
        const Tensor<float, Position::UB> out_2 = colors[128];  // #3300
        SetMaskCount();  // #3301
        SetVectorMask(64);  // #3301
        vmaxs(out_2.ptr(), out_2.ptr(), (float)(1e-30f), (uint8_t)(1), (uint16_t)1, (uint16_t)1, (uint8_t)0, (uint8_t)0, false, false);  // #3301
        SetMaskNorm();  // #3301
        ResetMask();  // #3301
        PipeBarrier<PIPE_V>();  // #3302
        SetMaskCount();  // #3303
        SetVectorMask(64);  // #3303
        vmins(out_2.ptr(), out_2.ptr(), (float)(1.0f), (uint8_t)(1), (uint16_t)1, (uint16_t)1, (uint8_t)0, (uint8_t)0, false, false);  // #3303
        SetMaskNorm();  // #3303
        ResetMask();  // #3303
        PipeBarrier<PIPE_V>();  // #3304
        SetMaskCount();  // #3305
        SetVectorMask(64);  // #3305
        vln(out_2.ptr(), out_2.ptr(), (uint8_t)(1), (uint16_t)1, (uint16_t)1, (uint8_t)0, (uint8_t)0);  // #3305
        SetMaskNorm();  // #3305
        ResetMask();  // #3305
        PipeBarrier<PIPE_V>();  // #3306
        SetMaskCount();  // #3307
        SetVectorMask(64);  // #3307
        vmuls(out_2.ptr(), out_2.ptr(), (float)(0.45454545454545453f), (uint8_t)(1), (uint16_t)1, (uint16_t)1, (uint16_t)0, (uint16_t)0);  // #3307
        SetMaskNorm();  // #3307
        ResetMask();  // #3307
        PipeBarrier<PIPE_V>();  // #3308
        SetMaskCount();  // #3309
        SetVectorMask(64);  // #3309
        vexp(out_2.ptr(), out_2.ptr(), (uint8_t)(1), (uint16_t)1, (uint16_t)1, (uint8_t)0, (uint8_t)0);  // #3309
        SetMaskNorm();  // #3309
        ResetMask();  // #3309
        PipeBarrier<PIPE_V>();  // #3310
        SetMaskCount();  // #3311
        SetVectorMask(64);  // #3311
        vmuls(out_2.ptr(), out_2.ptr(), (float)(255.0f), (uint8_t)(1), (uint16_t)1, (uint16_t)1, (uint16_t)0, (uint16_t)0);  // #3311
        SetMaskNorm();  // #3311
        ResetMask();  // #3311
        PipeBarrier<PIPE_V>();  // #3312
        const Tensor<float, Position::UB> view_178 = colors[192];  // #3313
        SetMaskCount();  // #3314
        SetVectorMask(64);  // #3314
        vmul(out_2.ptr(), out_2.ptr(), view_178.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #3314
        SetMaskNorm();  // #3314
        ResetMask();  // #3314
        PipeBarrier<PIPE_V>();  // #3315
        const Tensor<float, Position::UB> view_179 = colors;  // #3316
        const Tensor<float, Position::UB> view_180 = colors;  // #3317
        ResetMask();  // #3318
        vgather((__ubuf__ uint32_t*)(factors.ptr()), interleave.ptr(), (uint32_t)((uint64_t)(view_180.ptr()) + (uint64_t)(0)), (uint16_t)8, (uint8_t)(3));  // #3318
        PipeBarrier<PIPE_V>();  // #3319
        SetMaskCount();  // #3320
        SetVectorMask(192);  // #3320
        vmins(factors.ptr(), factors.ptr(), (float)(255.0f), (uint8_t)(3), (uint16_t)1, (uint16_t)1, (uint8_t)8, (uint8_t)8, false, false);  // #3320
        SetMaskNorm();  // #3320
        ResetMask();  // #3320
        PipeBarrier<PIPE_V>();  // #3321
        SetMaskCount();  // #3322
        SetVectorMask(192);  // #3322
        vadds(factors.ptr(), factors.ptr(), (float)(0.5f), (uint8_t)(3), (uint16_t)1, (uint16_t)1, (uint16_t)8, (uint16_t)8);  // #3322
        SetMaskNorm();  // #3322
        ResetMask();  // #3322
        PipeBarrier<PIPE_V>();  // #3323
        SetMaskCount();  // #3324
        SetVectorMask(192);  // #3324
        vconv_f322s16z(quantized.ptr(), factors.ptr(), (uint8_t)(3), (uint16_t)1, (uint16_t)1, (uint16_t)4, (uint16_t)8);  // #3324
        SetMaskNorm();  // #3324
        ResetMask();  // #3324
        PipeBarrier<PIPE_V>();  // #3325
        SetMaskCount();  // #3326
        SetVectorMask(192);  // #3326
        vconv_s162f16(half_.ptr(), quantized.ptr(), (uint8_t)(2), (uint16_t)1, (uint16_t)1, (uint16_t)8, (uint16_t)8);  // #3326
        SetMaskNorm();  // #3326
        ResetMask();  // #3326
        PipeBarrier<PIPE_V>();  // #3327
        SetMaskCount();  // #3328
        SetVectorMask(192);  // #3328
        vconv_f162u8z(packed.ptr(), half_.ptr(), (uint8_t)(2), (uint16_t)1, (uint16_t)1, (uint16_t)4, (uint16_t)8);  // #3328
        SetMaskNorm();  // #3328
        ResetMask();  // #3328
        flags.store(0, (int32_t)(invalid_face_4));  // #3330
        sampling_flags.store(0, (int32_t)(invalid_texture_4));  // #3332
        PipeBarrier<PIPE_ALL>();  // #3333
        const int32_t mul_468 = 3 * first;  // #3334
        const GMTensor<uint8_t> view_181 = rgb[((view * rgb_pitch) + mul_468)];  // #3338 #3335 #3336 #3337
        ub_to_gm_pad(view_181, packed, 1, 3 * valid, 0, 0);  // #3339 #3340
        const GMTensor<int32_t> view_182 = shade_status[((view * (blocks * 8)) + (group * 8))];  // #3343
        ub_to_gm_pad(view_182, flags, 1, 32, 0, 0);  // #3344
        const GMTensor<int32_t> view_183 = sample_status[((view * (blocks * 8)) + (group * 8))];  // #3347
        ub_to_gm_pad(view_183, sampling_flags, 1, 32, 0, 0);  // #3348
        PipeBarrier<PIPE_ALL>();  // #3349
    }
    return;  // #3352
}
