#pragma once
#include "tensorutils_cce.h"
using namespace ascrip;

__aicore__ inline void robo_twin_batch_shade_vec(GM_ADDR triangles_, GM_ADDR depth_, GM_ADDR vertices_, GM_ADDR faces_, GM_ADDR materials_, GM_ADDR texture_ids_, GM_ADDR world_from_camera_, GM_ADDR cameras_, GM_ADDR rays_, GM_ADDR light_, GM_ADDR mip_widths_, GM_ADDR mip_heights_, GM_ADDR mip_offsets_, GM_ADDR level_counts_, GM_ADDR atlas_, GM_ADDR rgb_, GM_ADDR shade_status_, GM_ADDR sample_status_, int32_t rgb_pixels, int32_t width, int32_t pixel_pitch, int32_t vertex_count, int32_t vertex_pitch, int32_t triangle_count, int32_t ray_count, int32_t blocks, int32_t mip_elements, int32_t slot_count, int32_t mip_stride, int64_t texture_elements, int32_t rgb_pitch, int32_t flip_v, int32_t views, GM_ADDR workspace)
{
    GMTensor<int32_t> triangles((__gm__ int32_t*)triangles_);
    GMTensor<int64_t> depth((__gm__ int64_t*)depth_);
    GMTensor<float> vertices((__gm__ float*)vertices_);
    GMTensor<int64_t> faces((__gm__ int64_t*)faces_);
    GMTensor<float> materials((__gm__ float*)materials_);
    GMTensor<int32_t> texture_ids((__gm__ int32_t*)texture_ids_);
    GMTensor<float> world_from_camera((__gm__ float*)world_from_camera_);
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
    const Tensor<float, Position::UB> camera_cache((uint64_t)(0));  // #2
    const float load = light.load(0);  // #5
    const float load_1 = light.load(1);  // #7
    const float load_2 = light.load(2);  // #9
    const float load_3 = light.load(3);  // #11
    const float load_4 = light.load(4);  // #13
    const int64_t texels = texture_elements / 3LL;  // #14
    const Tensor<int32_t, Position::UB> ids((uint64_t)(64));  // #15
    const Tensor<int64_t, Position::UB> raw_depth((uint64_t)(1088));  // #16
    const Tensor<float, Position::UB> view = raw_depth.as<float>();  // #17
    const Tensor<float, Position::UB> distances = raw_depth.as<float>();  // #18
    const Tensor<float, Position::UB> normals((uint64_t)(3136));  // #19
    const Tensor<float, Position::UB> unit((uint64_t)(3904));  // #20
    const Tensor<float, Position::UB> light_work((uint64_t)(4672));  // #21
    const Tensor<float, Position::UB> factors((uint64_t)(5440));  // #22
    const Tensor<float, Position::UB> colors((uint64_t)(5696));  // #23
    const Tensor<float, Position::UB> pooled((uint64_t)(6464));  // #24
    const Tensor<float, Position::UB> uv((uint64_t)(7232));  // #25
    const Tensor<float, Position::UB> rho((uint64_t)(7744));  // #26
    const Tensor<int32_t, Position::UB> lod((uint64_t)(8000));  // #27
    const Tensor<uint32_t, Position::UB> interleave((uint64_t)(8256));  // #28
    const Tensor<float, Position::UB> pixels((uint64_t)(9024));  // #29
    const Tensor<int16_t, Position::UB> integers((uint64_t)(9792));  // #30
    const Tensor<half, Position::UB> half_((uint64_t)(10176));  // #31
    const Tensor<uint8_t, Position::UB> packed((uint64_t)(10560));  // #32
    const Tensor<uint8_t, Position::UB> solid_mask((uint64_t)(10752));  // #33
    const Tensor<int32_t, Position::UB> solid_keys((uint64_t)(10784));  // #34
    const Tensor<uint8_t, Position::UB> solid_rgb((uint64_t)(10816));  // #35
    const Tensor<float, Position::UB> atlas_cache((uint64_t)(12352));  // #36
    const Tensor<int64_t, Position::UB> cache_keys((uint64_t)(45120));  // #37
    cache_keys.store(0, (int64_t)(-1LL));  // #40
    cache_keys.store(1, (int64_t)(-1LL));  // #43
    const Tensor<int32_t, Position::UB> shade_flags((uint64_t)(45152));  // #44
    const Tensor<int32_t, Position::UB> sample_flags((uint64_t)(45184));  // #45
    for (int32_t lane = 0; lane < 64; lane += 1) {  // #1604
        const int32_t mul = lane * 4;  // #47
        const int32_t mul_1 = lane * 3;  // #49
        interleave.store(mul_1, (uint32_t)((uint32_t)(mul)));  // #48 #52
        const int32_t mul_2 = mul + 256;  // #54
        interleave.store(mul_1 + 1, (uint32_t)((uint32_t)(mul_2)));  // #57 #55 #59
        const int32_t mul_4 = mul + 512;  // #61
        interleave.store(mul_1 + 2, (uint32_t)((uint32_t)(mul_4)));  // #64 #62 #66
    }
    SetMaskCount();  // #69
    SetVectorMask(8);  // #69
    vector_dup(shade_flags.ptr(), (int32_t)(0), (uint8_t)(1), (uint16_t)1, 1, (uint8_t)8, 0);  // #69
    SetMaskNorm();  // #69
    ResetMask();  // #69
    SetMaskCount();  // #70
    SetVectorMask(8);  // #70
    vector_dup(sample_flags.ptr(), (int32_t)(0), (uint8_t)(1), (uint16_t)1, 1, (uint8_t)8, 0);  // #70
    SetMaskNorm();  // #70
    ResetMask();  // #70
    PipeBarrier<PIPE_ALL>();  // #71
    for (int32_t view_1 = 0; view_1 < views; view_1 += 1) {  // #2516
        const GMTensor<float> view_2 = world_from_camera[(view_1 * 16)];  // #74
        gm_to_ub_pad(camera_cache, view_2, 1, 64, 0, 0);  // #75
        PipeBarrier<PIPE_V>();  // c220: V-V hazard #76
        SetMaskCount();  // #76
        SetVectorMask(8);  // #76
        vector_dup(solid_keys.ptr(), (int32_t)(-1), (uint8_t)(1), (uint16_t)1, 1, (uint8_t)8, 0);  // #76
        SetMaskNorm();  // #76
        ResetMask();  // #76
        PipeBarrier<PIPE_ALL>();  // #77
        const float fx = cameras.load(view_1 * 8);  // #80 #81
        const float x = load * camera_cache.load(0);  // #83 #84
        const float y = load_1 * camera_cache.load(1);  // #86 #87
        const float depth_1 = load_2 * camera_cache.load(2);  // #89 #90
        const float light_x = (x + y) + depth_1;  // #91 #92
        const float x_1 = load * camera_cache.load(4);  // #94 #95
        const float y_1 = load_1 * camera_cache.load(5);  // #97 #98
        const float depth_2 = load_2 * camera_cache.load(6);  // #100 #101
        const float light_y = (x_1 + y_1) + depth_2;  // #102 #103
        const float x_2 = load * camera_cache.load(8);  // #105 #106
        const float y_2 = load_1 * camera_cache.load(9);  // #108 #109
        const float depth_3 = load_2 * camera_cache.load(10);  // #111 #112
        const float light_z = (x_2 + y_2) + depth_3;  // #113 #114
        const int32_t vec_id = GetVecIdx();  // #115
        const int32_t vec_count = GetVecNum();  // #116
        for (int32_t group = vec_id; group < blocks; group += vec_count) {  // #2515
            const int32_t first = group * 64;  // #117
            const int32_t valid = Min(64, rgb_pixels - first);  // #118 #119
            const GMTensor<int32_t> view_3 = triangles[(view_1 * pixel_pitch)];  // #120
            const GMTensor<int64_t> view_4 = depth[(view_1 * pixel_pitch)];  // #121
            const int32_t idiv_1 = width / 2;  // #2522
            const int32_t idiv_2 = width % 2;  // #2523
            const bool idiv_3 = idiv_2 != 0;  // #2524
            const bool idiv_4 = width < 0;  // #2525
            const bool idiv_6 = idiv_4 != false;  // #2527
            const bool idiv_7 = idiv_3 && idiv_6;  // #2528
            const int32_t idiv_8 = (idiv_7) ? (1) : (0);  // #2529
            const int32_t half_width = idiv_1 - idiv_8;  // #122
            const int32_t idiv_9 = first / half_width;  // #2530
            const int32_t idiv_10 = first % half_width;  // #2531
            const bool idiv_11 = idiv_10 != 0;  // #2532
            const bool idiv_12 = first < 0;  // #2533
            const bool idiv_13 = half_width < 0;  // #2534
            const bool idiv_14 = idiv_12 != idiv_13;  // #2535
            const bool idiv_15 = idiv_11 && idiv_14;  // #2536
            const int32_t idiv_16 = (idiv_15) ? (1) : (0);  // #2537
            const int32_t div = idiv_9 - idiv_16;  // #123
            const int32_t mod = ascrip::FloorMod<int32_t>(first, half_width);  // #124
            if ((mod + valid) <= half_width) {  // #125 #126 #247
                const int32_t mul_7 = div * 2;  // #127
                const int32_t mul_9 = mod * 2;  // #130
                const int32_t offset = (mul_7 * width) + mul_9;  // #129 #131
                const int32_t length = 2 * valid;  // #132
                const Tensor<int32_t, Position::UB> view_5 = ids;  // #133
                const int32_t add_12 = offset + length;  // #134
                const GMTensor<int32_t> view_6 = triangles[((view_1 * pixel_pitch) + offset)];  // #136 #135
                const int32_t mul_199 = length * 4;  // #2517
                gm_to_ub_pad(view_5, view_6, 1, mul_199, 0, 0);  // #137
                const Tensor<int64_t, Position::UB> view_7 = raw_depth;  // #138
                const GMTensor<int64_t> view_8 = depth[((view_1 * pixel_pitch) + offset)];  // #141 #140
                const int32_t mul_200 = length * 8;  // #2518
                gm_to_ub_pad(view_7, view_8, 1, mul_200, 0, 0);  // #142
                const int32_t offset_1 = ((mul_7 + 1) * width) + mul_9;  // #144 #145 #147
                const Tensor<int32_t, Position::UB> view_9 = ids[128];  // #149
                const int32_t add_15 = offset_1 + length;  // #150
                const GMTensor<int32_t> view_10 = triangles[((view_1 * pixel_pitch) + offset_1)];  // #152 #151
                gm_to_ub_pad(view_9, view_10, 1, mul_199, 0, 0);  // #153
                const Tensor<int64_t, Position::UB> view_11 = raw_depth[128];  // #154
                const GMTensor<int64_t> view_12 = depth[((view_1 * pixel_pitch) + offset_1)];  // #157 #156
                gm_to_ub_pad(view_11, view_12, 1, mul_200, 0, 0);  // #158
            } else {
                for (int32_t lane_1 = 0; lane_1 < valid; lane_1 += 1) {  // #1605
                    const int32_t pixel = first + lane_1;  // #159
                    const int32_t idiv_17 = pixel / half_width;  // #2538
                    const int32_t idiv_18 = pixel % half_width;  // #2539
                    const bool idiv_19 = idiv_18 != 0;  // #2540
                    const bool idiv_20 = pixel < 0;  // #2541
                    const bool idiv_21 = half_width < 0;  // #2542
                    const bool idiv_22 = idiv_20 != idiv_21;  // #2543
                    const bool idiv_23 = idiv_19 && idiv_22;  // #2544
                    const int32_t idiv_24 = (idiv_23) ? (1) : (0);  // #2545
                    const int32_t div_1 = idiv_17 - idiv_24;  // #160
                    const int32_t offset_2 = 2 * ((div_1 * width) + ascrip::FloorMod<int32_t>(pixel, half_width));  // #161 #162 #163 #164
                    const int32_t tid = triangles.load((view_1 * pixel_pitch) + offset_2);  // #169 #170 #171
                    const int64_t bits = depth.load((view_1 * pixel_pitch) + offset_2);  // #173 #174 #175
                    const int32_t mul_17 = 2 * lane_1;  // #176
                    ids.store(mul_17, (int32_t)(tid));  // #179
                    raw_depth.store(mul_17, (int64_t)(bits));  // #183
                    const int32_t address_1 = offset_2 + 1;  // #186
                    const int32_t tid_1 = triangles.load((view_1 * pixel_pitch) + address_1);  // #188 #189 #190
                    const int64_t bits_1 = depth.load((view_1 * pixel_pitch) + address_1);  // #192 #193 #194
                    const int32_t add_26 = (2 * lane_1) + 1;  // #195 #196
                    ids.store(add_26, (int32_t)(tid_1));  // #198
                    raw_depth.store(add_26, (int64_t)(bits_1));  // #202
                    const int32_t add_28 = offset_2 + width;  // #204
                    const int32_t tid_2 = triangles.load((view_1 * pixel_pitch) + add_28);  // #207 #208 #209
                    const int64_t bits_2 = depth.load((view_1 * pixel_pitch) + add_28);  // #211 #212 #213
                    const int32_t mul_27 = 2 * lane_1;  // #214
                    const int32_t add_32 = 128 + mul_27;  // #217
                    ids.store(add_32, (int32_t)(tid_2));  // #218
                    raw_depth.store(add_32, (int64_t)(bits_2));  // #223
                    const int32_t address_3 = (offset_2 + width) + 1;  // #225 #226
                    const int32_t tid_3 = triangles.load((view_1 * pixel_pitch) + address_3);  // #228 #229 #230
                    const int64_t bits_3 = depth.load((view_1 * pixel_pitch) + address_3);  // #232 #233 #234
                    const int32_t add_38 = (2 * lane_1) + 1;  // #235 #236
                    const int32_t add_39 = 128 + add_38;  // #238
                    ids.store(add_39, (int32_t)(tid_3));  // #239
                    raw_depth.store(add_39, (int64_t)(bits_3));  // #244
                }
            }
            PipeBarrier<PIPE_ALL>();  // #248
            const bool cmp_1 = valid == 64;  // #252
            int32_t solid_5_state = 0;  // #1606
            if (cmp_1) {  // #314
                const int32_t triangle = ids.load(0);  // #254
                const Tensor<int32_t, Position::UB> view_13 = ids;  // #255
                vcmpvs_eq((__ubuf__ uint8_t*)(solid_mask.ptr()), view_13.ptr(), (int32_t)(triangle), (uint8_t)(4), (uint16_t)0, (uint16_t)1, (uint16_t)0, (uint16_t)8);  // #256
                PipeBarrier<PIPE_ALL>();  // #257
                const Tensor<uint64_t, Position::UB> view_14 = solid_mask.as<uint64_t>();  // #258
                const Tensor<uint64_t, Position::UB> point_37 = solid_mask.as<uint64_t>();  // #259
                const bool equal = point_37.load(0) == ~(0);  // #260 #262 #263
                bool equal_1_state = false;  // #1607
                if (equal) {  // #272
                    const Tensor<uint64_t, Position::UB> view_15 = solid_mask.as<uint64_t>();  // #264
                    const Tensor<uint64_t, Position::UB> point_38 = solid_mask.as<uint64_t>()[1];  // #265
                    equal_1_state = point_38.load(0) == ~(0);  // #266 #268 #269 #1608
                } else {
                    equal_1_state = equal;  // #1609
                }
                const bool equal_1 = (bool)(equal_1_state);  // #1610
                bool equal_2_state = false;  // #1611
                if (equal_1) {  // #281
                    const Tensor<uint64_t, Position::UB> view_16 = solid_mask.as<uint64_t>();  // #273
                    const Tensor<uint64_t, Position::UB> point_39 = solid_mask.as<uint64_t>()[2];  // #274
                    equal_2_state = point_39.load(0) == ~(0);  // #275 #277 #278 #1612
                } else {
                    equal_2_state = equal_1;  // #1613
                }
                const bool equal_2 = (bool)(equal_2_state);  // #1614
                bool equal_3_state = false;  // #1615
                if (equal_2) {  // #290
                    const Tensor<uint64_t, Position::UB> view_17 = solid_mask.as<uint64_t>();  // #282
                    const Tensor<uint64_t, Position::UB> point_40 = solid_mask.as<uint64_t>()[3];  // #283
                    equal_3_state = point_40.load(0) == ~(0);  // #284 #286 #287 #1616
                } else {
                    equal_3_state = equal_2;  // #1617
                }
                const bool equal_3 = (bool)(equal_3_state);  // #1618
                int32_t solid_4_state = 0;  // #1619
                if (equal_3) {  // #311
                    const bool cmp_5 = triangle == 2147483647;  // #291
                    int32_t solid_3_state = 0;  // #1620
                    if (cmp_5) {  // #308
                        solid_3_state = triangle;  // #1621
                    } else {
                        const bool cmp_6 = triangle >= 0;  // #292
                        bool choice_state = false;  // #1622
                        if (cmp_6) {  // #296
                            choice_state = triangle < triangle_count;  // #293 #1623
                        } else {
                            choice_state = false;  // #1624
                        }
                        const bool choice = (bool)(choice_state);  // #1625
                        int32_t solid_2_state = 0;  // #1626
                        if (choice) {  // #305
                            const bool cmp_8 = texture_ids.load(triangle) < 0;  // #298 #299
                            int32_t solid_1_state = 0;  // #1627
                            if (cmp_8) {  // #302
                                solid_1_state = triangle;  // #1628
                            } else {
                                solid_1_state = -1;  // #1629
                            }
                            solid_2_state = (int32_t)(solid_1_state);  // #1630 #1631
                        } else {
                            solid_2_state = -1;  // #1632
                        }
                        solid_3_state = (int32_t)(solid_2_state);  // #1633 #1634
                    }
                    solid_4_state = (int32_t)(solid_3_state);  // #1635 #1636
                } else {
                    solid_4_state = -1;  // #1637
                }
                solid_5_state = (int32_t)(solid_4_state);  // #1638 #1639
            } else {
                solid_5_state = -1;  // #1640
            }
            const int32_t solid_5 = (int32_t)(solid_5_state);  // #1641
            const bool cmp_9 = solid_5 >= 0;  // #315
            int32_t sample_error_2_state = 0;  // #1642
            int32_t shade_error_2_state = 0;  // #1643
            if (cmp_9) {  // #1584
                const int32_t slot = solid_5 & 7;  // #316
                if (solid_keys.load(slot) != solid_5) {  // #318 #319 #505
                    if (solid_5 == 2147483647) {  // #320 #483
                        SetMaskCount();  // #321
                        SetVectorMask(192);  // #321
                        vector_dup(pooled.ptr(), (float)(740.0f), (uint8_t)(3), (uint16_t)1, 1, (uint8_t)8, 0);  // #321
                        SetMaskNorm();  // #321
                        ResetMask();  // #321
                    } else {
                        const int64_t load_20 = faces.load(solid_5 * 3);  // #323 #324
                        const float load_21 = vertices.load(load_20 * 3LL);  // #326 #327
                        const float load_22 = vertices.load((load_20 * 3LL) + 1LL);  // #329 #330 #331
                        const float load_23 = vertices.load((load_20 * 3LL) + 2LL);  // #333 #334 #335
                        const int64_t load_24 = faces.load((solid_5 * 3) + 1);  // #337 #338 #339
                        const float sub_6 = vertices.load(load_24 * 3LL) - load_21;  // #341 #342 #351
                        const float sub_7 = vertices.load((load_24 * 3LL) + 1LL) - load_22;  // #344 #345 #346 #352
                        const float sub_8 = vertices.load((load_24 * 3LL) + 2LL) - load_23;  // #348 #349 #350 #353
                        const int64_t load_28 = faces.load((solid_5 * 3) + 2);  // #355 #356 #357
                        const float sub_9 = vertices.load(load_28 * 3LL) - load_21;  // #359 #360 #369
                        const float sub_10 = vertices.load((load_28 * 3LL) + 1LL) - load_22;  // #362 #363 #364 #370
                        const float sub_11 = vertices.load((load_28 * 3LL) + 2LL) - load_23;  // #366 #367 #368 #371
                        const Tensor<float, Position::UB> view_18 = normals;  // #372
                        SetMaskCount();  // #373 #374 #375 #376
                        SetVectorMask(64);  // #376
                        vector_dup(view_18.ptr(), (float)((sub_7 * sub_11) - (sub_8 * sub_10)), (uint8_t)(1), (uint16_t)1, 1, (uint8_t)8, 0);  // #376
                        SetMaskNorm();  // #376
                        ResetMask();  // #376
                        const Tensor<float, Position::UB> view_19 = normals[64];  // #377
                        PipeBarrier<PIPE_V>();  // c220: V-V hazard #378 #379 #380 #381
                        SetMaskCount();  // #381
                        SetVectorMask(64);  // #381
                        vector_dup(view_19.ptr(), (float)((sub_6 * sub_10) - (sub_7 * sub_9)), (uint8_t)(1), (uint16_t)1, 1, (uint8_t)8, 0);  // #381
                        SetMaskNorm();  // #381
                        ResetMask();  // #381
                        const Tensor<float, Position::UB> view_20 = normals[128];  // #382
                        PipeBarrier<PIPE_V>();  // c220: V-V hazard #383 #384 #385 #386
                        SetMaskCount();  // #386
                        SetVectorMask(64);  // #386
                        vector_dup(view_20.ptr(), (float)((sub_8 * sub_9) - (sub_6 * sub_11)), (uint8_t)(1), (uint16_t)1, 1, (uint8_t)8, 0);  // #386
                        SetMaskNorm();  // #386
                        ResetMask();  // #386
                        const float base = materials.load(solid_5 * 10);  // #388 #389
                        const Tensor<float, Position::UB> view_21 = colors;  // #390
                        SetMaskCount();  // #391
                        SetVectorMask(64);  // #391
                        vector_dup(view_21.ptr(), (float)(base), (uint8_t)(1), (uint16_t)1, 1, (uint8_t)8, 0);  // #391
                        SetMaskNorm();  // #391
                        ResetMask();  // #391
                        const float base_1 = materials.load((solid_5 * 10) + 1);  // #393 #394 #395
                        const Tensor<float, Position::UB> view_22 = colors[64];  // #396
                        PipeBarrier<PIPE_V>();  // c220: V-V hazard #397
                        SetMaskCount();  // #397
                        SetVectorMask(64);  // #397
                        vector_dup(view_22.ptr(), (float)(base_1), (uint8_t)(1), (uint16_t)1, 1, (uint8_t)8, 0);  // #397
                        SetMaskNorm();  // #397
                        ResetMask();  // #397
                        const float base_2 = materials.load((solid_5 * 10) + 2);  // #399 #400 #401
                        const Tensor<float, Position::UB> view_23 = colors[128];  // #402
                        PipeBarrier<PIPE_V>();  // c220: V-V hazard #403
                        SetMaskCount();  // #403
                        SetVectorMask(64);  // #403
                        vector_dup(view_23.ptr(), (float)(base_2), (uint8_t)(1), (uint16_t)1, 1, (uint8_t)8, 0);  // #403
                        SetMaskNorm();  // #403
                        ResetMask();  // #403
                        PipeBarrier<PIPE_V>();  // #404
                        const Tensor<float, Position::UB> view_24 = light_work;  // #405
                        const Tensor<float, Position::UB> view_25 = normals;  // #406
                        const Tensor<float, Position::UB> view_26 = normals;  // #407
                        SetMaskCount();  // #408
                        SetVectorMask(64);  // #408
                        vmul(view_24.ptr(), view_25.ptr(), view_26.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #408
                        SetMaskNorm();  // #408
                        ResetMask();  // #408
                        const Tensor<float, Position::UB> view_27 = light_work[64];  // #409
                        const Tensor<float, Position::UB> view_28 = normals[64];  // #410
                        const Tensor<float, Position::UB> view_29 = normals[64];  // #411
                        PipeBarrier<PIPE_V>();  // c220: V-V hazard #412
                        SetMaskCount();  // #412
                        SetVectorMask(64);  // #412
                        vmul(view_27.ptr(), view_28.ptr(), view_29.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #412
                        SetMaskNorm();  // #412
                        ResetMask();  // #412
                        const Tensor<float, Position::UB> view_30 = light_work[128];  // #413
                        const Tensor<float, Position::UB> view_31 = normals[128];  // #414
                        const Tensor<float, Position::UB> view_32 = normals[128];  // #415
                        PipeBarrier<PIPE_V>();  // c220: V-V hazard #416
                        SetMaskCount();  // #416
                        SetVectorMask(64);  // #416
                        vmul(view_30.ptr(), view_31.ptr(), view_32.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #416
                        SetMaskNorm();  // #416
                        ResetMask();  // #416
                        PipeBarrier<PIPE_V>();  // #417
                        const Tensor<float, Position::UB> view_33 = light_work;  // #418
                        const Tensor<float, Position::UB> view_34 = light_work[64];  // #419
                        SetMaskCount();  // #420
                        SetVectorMask(64);  // #420
                        vadd(factors.ptr(), view_33.ptr(), view_34.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #420
                        SetMaskNorm();  // #420
                        ResetMask();  // #420
                        PipeBarrier<PIPE_V>();  // #421
                        const Tensor<float, Position::UB> view_35 = light_work[128];  // #422
                        SetMaskCount();  // #423
                        SetVectorMask(64);  // #423
                        vadd(factors.ptr(), factors.ptr(), view_35.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #423
                        SetMaskNorm();  // #423
                        ResetMask();  // #423
                        PipeBarrier<PIPE_V>();  // #424
                        SetMaskCount();  // #425
                        SetVectorMask(64);  // #425
                        vsqrt(factors.ptr(), factors.ptr(), (uint8_t)(1), (uint16_t)1, (uint16_t)1, (uint8_t)0, (uint8_t)0);  // #425
                        SetMaskNorm();  // #425
                        ResetMask();  // #425
                        PipeBarrier<PIPE_V>();  // #426
                        SetMaskCount();  // #427
                        SetVectorMask(64);  // #427
                        vmaxs(factors.ptr(), factors.ptr(), (float)(1e-12f), (uint8_t)(1), (uint16_t)1, (uint16_t)1, (uint8_t)0, (uint8_t)0, false, false);  // #427
                        SetMaskNorm();  // #427
                        ResetMask();  // #427
                        PipeBarrier<PIPE_V>();  // #428
                        const Tensor<float, Position::UB> view_36 = unit;  // #429
                        const Tensor<float, Position::UB> view_37 = normals;  // #430
                        SetMaskCount();  // #431
                        SetVectorMask(64);  // #431
                        vdiv(view_36.ptr(), view_37.ptr(), factors.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #431
                        SetMaskNorm();  // #431
                        ResetMask();  // #431
                        const Tensor<float, Position::UB> view_38 = unit[64];  // #432
                        const Tensor<float, Position::UB> view_39 = normals[64];  // #433
                        PipeBarrier<PIPE_V>();  // c220: V-V hazard #434
                        SetMaskCount();  // #434
                        SetVectorMask(64);  // #434
                        vdiv(view_38.ptr(), view_39.ptr(), factors.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #434
                        SetMaskNorm();  // #434
                        ResetMask();  // #434
                        const Tensor<float, Position::UB> view_40 = unit[128];  // #435
                        const Tensor<float, Position::UB> view_41 = normals[128];  // #436
                        PipeBarrier<PIPE_V>();  // c220: V-V hazard #437
                        SetMaskCount();  // #437
                        SetVectorMask(64);  // #437
                        vdiv(view_40.ptr(), view_41.ptr(), factors.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #437
                        SetMaskNorm();  // #437
                        ResetMask();  // #437
                        PipeBarrier<PIPE_V>();  // #438
                        const Tensor<float, Position::UB> view_42 = light_work;  // #439
                        const Tensor<float, Position::UB> view_43 = unit;  // #440
                        SetMaskCount();  // #441
                        SetVectorMask(64);  // #441
                        vmuls(view_42.ptr(), view_43.ptr(), (float)(light_x), (uint8_t)(1), (uint16_t)1, (uint16_t)1, (uint16_t)0, (uint16_t)0);  // #441
                        SetMaskNorm();  // #441
                        ResetMask();  // #441
                        const Tensor<float, Position::UB> view_44 = light_work[64];  // #442
                        const Tensor<float, Position::UB> view_45 = unit[64];  // #443
                        PipeBarrier<PIPE_V>();  // c220: V-V hazard #444
                        SetMaskCount();  // #444
                        SetVectorMask(64);  // #444
                        vmuls(view_44.ptr(), view_45.ptr(), (float)(light_z), (uint8_t)(1), (uint16_t)1, (uint16_t)1, (uint16_t)0, (uint16_t)0);  // #444
                        SetMaskNorm();  // #444
                        ResetMask();  // #444
                        const Tensor<float, Position::UB> view_46 = light_work[128];  // #445
                        const Tensor<float, Position::UB> view_47 = unit[128];  // #446
                        PipeBarrier<PIPE_V>();  // c220: V-V hazard #447
                        SetMaskCount();  // #447
                        SetVectorMask(64);  // #447
                        vmuls(view_46.ptr(), view_47.ptr(), (float)(light_y), (uint8_t)(1), (uint16_t)1, (uint16_t)1, (uint16_t)0, (uint16_t)0);  // #447
                        SetMaskNorm();  // #447
                        ResetMask();  // #447
                        PipeBarrier<PIPE_V>();  // #448
                        const Tensor<float, Position::UB> view_48 = light_work;  // #449
                        const Tensor<float, Position::UB> view_49 = light_work[64];  // #450
                        SetMaskCount();  // #451
                        SetVectorMask(64);  // #451
                        vadd(factors.ptr(), view_48.ptr(), view_49.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #451
                        SetMaskNorm();  // #451
                        ResetMask();  // #451
                        PipeBarrier<PIPE_V>();  // #452
                        const Tensor<float, Position::UB> view_50 = light_work[128];  // #453
                        SetMaskCount();  // #454
                        SetVectorMask(64);  // #454
                        vadd(factors.ptr(), factors.ptr(), view_50.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #454
                        SetMaskNorm();  // #454
                        ResetMask();  // #454
                        PipeBarrier<PIPE_V>();  // #455
                        SetMaskCount();  // #456
                        SetVectorMask(64);  // #456
                        vabs(factors.ptr(), factors.ptr(), (uint8_t)(1), (uint16_t)1, (uint16_t)1, (uint8_t)0, (uint8_t)0);  // #456
                        SetMaskNorm();  // #456
                        ResetMask();  // #456
                        PipeBarrier<PIPE_V>();  // #457
                        SetMaskCount();  // #458
                        SetVectorMask(64);  // #458
                        vmuls(factors.ptr(), factors.ptr(), (float)(0.7f), (uint8_t)(1), (uint16_t)1, (uint16_t)1, (uint16_t)0, (uint16_t)0);  // #458
                        SetMaskNorm();  // #458
                        ResetMask();  // #458
                        PipeBarrier<PIPE_V>();  // #459
                        SetMaskCount();  // #460
                        SetVectorMask(64);  // #460
                        vadds(factors.ptr(), factors.ptr(), (float)(0.3f), (uint8_t)(1), (uint16_t)1, (uint16_t)1, (uint16_t)0, (uint16_t)0);  // #460
                        SetMaskNorm();  // #460
                        ResetMask();  // #460
                        PipeBarrier<PIPE_V>();  // #461
                        SetMaskCount();  // #462
                        SetVectorMask(192);  // #462
                        vmaxs(colors.ptr(), colors.ptr(), (float)(1e-30f), (uint8_t)(3), (uint16_t)1, (uint16_t)1, (uint8_t)8, (uint8_t)8, false, false);  // #462
                        SetMaskNorm();  // #462
                        ResetMask();  // #462
                        PipeBarrier<PIPE_V>();  // #463
                        SetMaskCount();  // #464
                        SetVectorMask(192);  // #464
                        vmins(colors.ptr(), colors.ptr(), (float)(1.0f), (uint8_t)(3), (uint16_t)1, (uint16_t)1, (uint8_t)8, (uint8_t)8, false, false);  // #464
                        SetMaskNorm();  // #464
                        ResetMask();  // #464
                        PipeBarrier<PIPE_V>();  // #465
                        SetMaskCount();  // #466
                        SetVectorMask(192);  // #466
                        vln(colors.ptr(), colors.ptr(), (uint8_t)(3), (uint16_t)1, (uint16_t)1, (uint8_t)8, (uint8_t)8);  // #466
                        SetMaskNorm();  // #466
                        ResetMask();  // #466
                        PipeBarrier<PIPE_V>();  // #467
                        SetMaskCount();  // #468
                        SetVectorMask(192);  // #468
                        vmuls(colors.ptr(), colors.ptr(), (float)(load_3), (uint8_t)(3), (uint16_t)1, (uint16_t)1, (uint16_t)8, (uint16_t)8);  // #468
                        SetMaskNorm();  // #468
                        ResetMask();  // #468
                        PipeBarrier<PIPE_V>();  // #469
                        SetMaskCount();  // #470
                        SetVectorMask(192);  // #470
                        vexp(colors.ptr(), colors.ptr(), (uint8_t)(3), (uint16_t)1, (uint16_t)1, (uint8_t)8, (uint8_t)8);  // #470
                        SetMaskNorm();  // #470
                        ResetMask();  // #470
                        PipeBarrier<PIPE_V>();  // #471
                        SetMaskCount();  // #472
                        SetVectorMask(192);  // #472
                        vmuls(colors.ptr(), colors.ptr(), (float)(255.0f), (uint8_t)(3), (uint16_t)1, (uint16_t)1, (uint16_t)8, (uint16_t)8);  // #472
                        SetMaskNorm();  // #472
                        ResetMask();  // #472
                        PipeBarrier<PIPE_V>();  // #473
                        vmul(colors.ptr(), colors.ptr(), factors.ptr(), (uint8_t)(3), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)8, (uint8_t)8, (uint8_t)0);  // #474
                        PipeBarrier<PIPE_V>();  // #475
                        SetMaskCount();  // #476
                        SetVectorMask(192);  // #476
                        vmins(colors.ptr(), colors.ptr(), (float)(255.0f), (uint8_t)(3), (uint16_t)1, (uint16_t)1, (uint8_t)8, (uint8_t)8, false, false);  // #476
                        SetMaskNorm();  // #476
                        ResetMask();  // #476
                        PipeBarrier<PIPE_ALL>();  // #477
                        SetMaskCount();  // #478
                        SetVectorMask(192);  // #478
                        vadd(pooled.ptr(), colors.ptr(), colors.ptr(), (uint8_t)(3), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)8, (uint8_t)8, (uint8_t)8);  // #478
                        SetMaskNorm();  // #478
                        ResetMask();  // #478
                        PipeBarrier<PIPE_V>();  // #479
                        SetMaskCount();  // #480
                        SetVectorMask(192);  // #480
                        vadd(pooled.ptr(), pooled.ptr(), colors.ptr(), (uint8_t)(3), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)8, (uint8_t)8, (uint8_t)8);  // #480
                        SetMaskNorm();  // #480
                        ResetMask();  // #480
                        PipeBarrier<PIPE_V>();  // #481
                        SetMaskCount();  // #482
                        SetVectorMask(192);  // #482
                        vadd(pooled.ptr(), pooled.ptr(), colors.ptr(), (uint8_t)(3), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)8, (uint8_t)8, (uint8_t)8);  // #482
                        SetMaskNorm();  // #482
                        ResetMask();  // #482
                    }
                    PipeBarrier<PIPE_V>();  // #484
                    SetMaskCount();  // #485
                    SetVectorMask(192);  // #485
                    vmuls(pooled.ptr(), pooled.ptr(), (float)(0.25f), (uint8_t)(3), (uint16_t)1, (uint16_t)1, (uint16_t)8, (uint16_t)8);  // #485
                    SetMaskNorm();  // #485
                    ResetMask();  // #485
                    PipeBarrier<PIPE_V>();  // #486
                    const Tensor<float, Position::UB> view_51 = pooled;  // #487
                    ResetMask();  // #488
                    vgather((__ubuf__ uint32_t*)(pixels.ptr()), interleave.ptr(), (uint32_t)((uint64_t)(view_51.ptr()) + (uint64_t)(0)), (uint16_t)8, (uint8_t)(3));  // #488
                    PipeBarrier<PIPE_V>();  // #489
                    SetMaskCount();  // #490
                    SetVectorMask(192);  // #490
                    vadds(pixels.ptr(), pixels.ptr(), (float)(0.5f), (uint8_t)(3), (uint16_t)1, (uint16_t)1, (uint16_t)8, (uint16_t)8);  // #490
                    SetMaskNorm();  // #490
                    ResetMask();  // #490
                    PipeBarrier<PIPE_V>();  // #491
                    SetMaskCount();  // #492
                    SetVectorMask(192);  // #492
                    vconv_f322s16z(integers.ptr(), pixels.ptr(), (uint8_t)(3), (uint16_t)1, (uint16_t)1, (uint16_t)4, (uint16_t)8);  // #492
                    SetMaskNorm();  // #492
                    ResetMask();  // #492
                    PipeBarrier<PIPE_V>();  // #493
                    SetMaskCount();  // #494
                    SetVectorMask(192);  // #494
                    vconv_s162f16(half_.ptr(), integers.ptr(), (uint8_t)(2), (uint16_t)1, (uint16_t)1, (uint16_t)8, (uint16_t)8);  // #494
                    SetMaskNorm();  // #494
                    ResetMask();  // #494
                    PipeBarrier<PIPE_V>();  // #495
                    SetMaskCount();  // #496
                    SetVectorMask(192);  // #496
                    vconv_f162u8z(packed.ptr(), half_.ptr(), (uint8_t)(2), (uint16_t)1, (uint16_t)1, (uint16_t)4, (uint16_t)8);  // #496
                    SetMaskNorm();  // #496
                    ResetMask();  // #496
                    PipeBarrier<PIPE_ALL>();  // #497
                    const Tensor<uint8_t, Position::UB> view_52 = solid_rgb[(slot * 192)];  // #500
                    ub_to_ub(view_52, packed, 1, 6, 0, 0);  // #501
                    solid_keys.store(slot, (int32_t)(solid_5));  // #503
                    PipeBarrier<PIPE_ALL>();  // #504
                }
                const int32_t mul_55 = 3 * first;  // #506
                const GMTensor<uint8_t> view_53 = rgb[((view_1 * rgb_pitch) + mul_55)];  // #510 #507 #508 #509
                const Tensor<uint8_t, Position::UB> view_54 = solid_rgb[(slot * 192)];  // #511
                ub_to_gm_pad(view_53, view_54, 1, 3 * valid, 0, 0);  // #512 #513
                sample_error_2_state = 0;  // #1644
                shade_error_2_state = 0;  // #1645
            } else {
                SetMaskCount();  // #514
                SetVectorMask(192);  // #514
                vector_dup(pooled.ptr(), (float)(0.0f), (uint8_t)(3), (uint16_t)1, 1, (uint8_t)8, 0);  // #514
                SetMaskNorm();  // #514
                ResetMask();  // #514
                int32_t sample_error_1_state = 0;  // #1646
                int32_t shade_error_1_state = 0;  // #1647
                for (int32_t sample = 0; sample < 4; sample += 1) {  // #2508
                    const int32_t sample_error_carry = (int32_t)(sample_error_1_state);  // #1648
                    const int32_t shade_error_carry = (int32_t)(shade_error_1_state);  // #1649
                    PipeBarrier<PIPE_V>();  // c220: V-V hazard #515
                    SetMaskCount();  // #515
                    SetVectorMask(192);  // #515
                    vector_dup(normals.ptr(), (float)(0.0f), (uint8_t)(3), (uint16_t)1, 1, (uint8_t)8, 0);  // #515
                    SetMaskNorm();  // #515
                    ResetMask();  // #515
                    SetMaskCount();  // #516
                    SetVectorMask(192);  // #516
                    vector_dup(colors.ptr(), (float)(0.0f), (uint8_t)(3), (uint16_t)1, 1, (uint8_t)8, 0);  // #516
                    SetMaskNorm();  // #516
                    ResetMask();  // #516
                    SetMaskCount();  // #517
                    SetVectorMask(64);  // #517
                    vector_dup(rho.ptr(), (float)(1.0f), (uint8_t)(1), (uint16_t)1, 1, (uint8_t)8, 0);  // #517
                    SetMaskNorm();  // #517
                    ResetMask();  // #517
                    PipeBarrier<PIPE_ALL>();  // #518
                    const int32_t mod_2 = sample & 1;  // #519
                    const int32_t div_2 = sample / 2;  // #520
                    const int32_t idiv_25 = width / 2;  // #2546
                    const int32_t idiv_26 = width % 2;  // #2547
                    const bool idiv_27 = idiv_26 != 0;  // #2548
                    const bool idiv_28 = width < 0;  // #2549
                    const bool idiv_30 = idiv_28 != false;  // #2551
                    const bool idiv_31 = idiv_27 && idiv_30;  // #2552
                    const int32_t idiv_32 = (idiv_31) ? (1) : (0);  // #2553
                    const int32_t half_width_1 = idiv_25 - idiv_32;  // #521
                    const float zero = (float)(0.0f);  // #525
                    bool background_2_state = false;  // #1650
                    float d00_3_state = zero;  // #1651
                    float d01_3_state = zero;  // #1652
                    float d11_3_state = zero;  // #1653
                    float den_4_state = zero;  // #1654
                    float density_4_state = zero;  // #1655
                    float e0x_2_state = zero;  // #1656
                    float e0y_2_state = zero;  // #1657
                    float e0z_2_state = zero;  // #1658
                    float e1x_2_state = zero;  // #1659
                    float e1y_2_state = zero;  // #1660
                    float e1z_2_state = zero;  // #1661
                    int32_t error_3_state = 0;  // #1662
                    int32_t last_3_state = -1;  // #1663
                    float nx_3_state = zero;  // #1664
                    float ny_3_state = zero;  // #1665
                    float nz_3_state = zero;  // #1666
                    float ox_2_state = zero;  // #1667
                    float oy_2_state = zero;  // #1668
                    float oz_2_state = zero;  // #1669
                    int32_t slot_5_state = -1;  // #1670
                    bool textured_3_state = false;  // #1671
                    float u0_4_state = zero;  // #1672
                    float u1_4_state = zero;  // #1673
                    float u2_4_state = zero;  // #1674
                    float v0_4_state = zero;  // #1675
                    float v1_4_state = zero;  // #1676
                    float v2_4_state = zero;  // #1677
                    for (int32_t lane_2 = 0; lane_2 < valid; lane_2 += 1) {  // #2018
                        const bool background_carry = (bool)(background_2_state);  // #1678
                        const float d00_carry = (float)(d00_3_state);  // #1679
                        const float d01_carry = (float)(d01_3_state);  // #1680
                        const float d11_carry = (float)(d11_3_state);  // #1681
                        const float den_carry = (float)(den_4_state);  // #1682
                        const float density_carry = (float)(density_4_state);  // #1683
                        const float e0x_carry = (float)(e0x_2_state);  // #1684
                        const float e0y_carry = (float)(e0y_2_state);  // #1685
                        const float e0z_carry = (float)(e0z_2_state);  // #1686
                        const float e1x_carry = (float)(e1x_2_state);  // #1687
                        const float e1y_carry = (float)(e1y_2_state);  // #1688
                        const float e1z_carry = (float)(e1z_2_state);  // #1689
                        const int32_t error_carry = (int32_t)(error_3_state);  // #1690
                        const int32_t last_carry = (int32_t)(last_3_state);  // #1691
                        const float nx_carry = (float)(nx_3_state);  // #1692
                        const float ny_carry = (float)(ny_3_state);  // #1693
                        const float nz_carry = (float)(nz_3_state);  // #1694
                        const float ox_carry = (float)(ox_2_state);  // #1695
                        const float oy_carry = (float)(oy_2_state);  // #1696
                        const float oz_carry = (float)(oz_2_state);  // #1697
                        const int32_t slot_carry = (int32_t)(slot_5_state);  // #1698
                        const bool textured_carry = (bool)(textured_3_state);  // #1699
                        const float u0_carry = (float)(u0_4_state);  // #1700
                        const float u1_carry = (float)(u1_4_state);  // #1701
                        const float u2_carry = (float)(u2_4_state);  // #1702
                        const float v0_carry = (float)(v0_4_state);  // #1703
                        const float v1_carry = (float)(v1_4_state);  // #1704
                        const float v2_carry = (float)(v2_4_state);  // #1705
                        const int32_t add_54 = (2 * lane_2) + mod_2;  // #526 #527
                        const int32_t tid_4 = ids.load((div_2 * 128) + add_54);  // #529 #530 #531
                        const bool cmp_12 = tid_4 >= 0;  // #532
                        bool choice_1_state = false;  // #1706
                        if (cmp_12) {  // #536
                            choice_1_state = tid_4 < triangle_count;  // #533 #1707
                        } else {
                            choice_1_state = false;  // #1708
                        }
                        const bool choice_1 = (bool)(choice_1_state);  // #1709
                        bool background_1_state = false;  // #1710
                        float d00_2_state = 0.0f;  // #1711
                        float d01_2_state = 0.0f;  // #1712
                        float d11_2_state = 0.0f;  // #1713
                        float den_3_state = 0.0f;  // #1714
                        float density_3_state = 0.0f;  // #1715
                        float e0x_1_state = 0.0f;  // #1716
                        float e0y_1_state = 0.0f;  // #1717
                        float e0z_1_state = 0.0f;  // #1718
                        float e1x_1_state = 0.0f;  // #1719
                        float e1y_1_state = 0.0f;  // #1720
                        float e1z_1_state = 0.0f;  // #1721
                        int32_t error_2_state = 0;  // #1722
                        int32_t last_2_state = 0;  // #1723
                        float nx_2_state = 0.0f;  // #1724
                        float ny_2_state = 0.0f;  // #1725
                        float nz_2_state = 0.0f;  // #1726
                        float ox_1_state = 0.0f;  // #1727
                        float oy_1_state = 0.0f;  // #1728
                        float oz_1_state = 0.0f;  // #1729
                        int32_t slot_4_state = 0;  // #1730
                        bool textured_2_state = false;  // #1731
                        float u0_3_state = 0.0f;  // #1732
                        float u1_3_state = 0.0f;  // #1733
                        float u2_3_state = 0.0f;  // #1734
                        float v0_3_state = 0.0f;  // #1735
                        float v1_3_state = 0.0f;  // #1736
                        float v2_3_state = 0.0f;  // #1737
                        if (choice_1) {  // #789
                            const bool cmp_14 = tid_4 != last_carry;  // #537
                            float d00_1_state = 0.0f;  // #1738
                            float d01_1_state = 0.0f;  // #1739
                            float d11_1_state = 0.0f;  // #1740
                            float den_2_state = 0.0f;  // #1741
                            float density_2_state = 0.0f;  // #1742
                            float e0x_state = 0.0f;  // #1743
                            float e0y_state = 0.0f;  // #1744
                            float e0z_state = 0.0f;  // #1745
                            float e1x_state = 0.0f;  // #1746
                            float e1y_state = 0.0f;  // #1747
                            float e1z_state = 0.0f;  // #1748
                            int32_t last_1_state = 0;  // #1749
                            float nx_1_state = 0.0f;  // #1750
                            float ny_1_state = 0.0f;  // #1751
                            float nz_1_state = 0.0f;  // #1752
                            float ox_state = 0.0f;  // #1753
                            float oy_state = 0.0f;  // #1754
                            float oz_state = 0.0f;  // #1755
                            int32_t slot_3_state = 0;  // #1756
                            bool textured_1_state = false;  // #1757
                            float u0_2_state = 0.0f;  // #1758
                            float u1_2_state = 0.0f;  // #1759
                            float u2_2_state = 0.0f;  // #1760
                            float v0_2_state = 0.0f;  // #1761
                            float v1_2_state = 0.0f;  // #1762
                            float v2_2_state = 0.0f;  // #1763
                            if (cmp_14) {  // #651
                                const int64_t load_32 = faces.load(tid_4 * 3);  // #539 #540
                                const float load_33 = vertices.load(load_32 * 3LL);  // #542 #543
                                const float load_34 = vertices.load((load_32 * 3LL) + 1LL);  // #545 #546 #547
                                const float load_35 = vertices.load((load_32 * 3LL) + 2LL);  // #549 #550 #551
                                const int64_t load_36 = faces.load((tid_4 * 3) + 1);  // #553 #554 #555
                                const float sub_17 = vertices.load(load_36 * 3LL) - load_33;  // #557 #558 #567
                                const float sub_18 = vertices.load((load_36 * 3LL) + 1LL) - load_34;  // #560 #561 #562 #568
                                const float sub_19 = vertices.load((load_36 * 3LL) + 2LL) - load_35;  // #564 #565 #566 #569
                                const int64_t load_40 = faces.load((tid_4 * 3) + 2);  // #571 #572 #573
                                const float sub_20 = vertices.load(load_40 * 3LL) - load_33;  // #575 #576 #585
                                const float sub_21 = vertices.load((load_40 * 3LL) + 1LL) - load_34;  // #578 #579 #580 #586
                                const float sub_22 = vertices.load((load_40 * 3LL) + 2LL) - load_35;  // #582 #583 #584 #587
                                const float nx = (sub_18 * sub_22) - (sub_19 * sub_21);  // #588 #589 #590
                                const float ny = (sub_19 * sub_20) - (sub_17 * sub_22);  // #591 #592 #593
                                const float nz = (sub_17 * sub_21) - (sub_18 * sub_20);  // #594 #595 #596
                                const int32_t slot_2 = texture_ids.load(tid_4);  // #598
                                const bool cmp_15 = slot_2 >= 0;  // #599
                                float d00_state = 0.0f;  // #1764
                                float d01_state = 0.0f;  // #1765
                                float d11_state = 0.0f;  // #1766
                                float den_1_state = 0.0f;  // #1767
                                float density_1_state = 0.0f;  // #1768
                                bool textured_state = false;  // #1769
                                float u0_1_state = 0.0f;  // #1770
                                float u1_1_state = 0.0f;  // #1771
                                float u2_1_state = 0.0f;  // #1772
                                float v0_1_state = 0.0f;  // #1773
                                float v1_1_state = 0.0f;  // #1774
                                float v2_1_state = 0.0f;  // #1775
                                if (cmp_15) {  // #648
                                    const float add_65 = ((sub_17 * sub_17) + (sub_19 * sub_19)) + (sub_18 * sub_18);  // #600 #601 #602 #603 #604
                                    const float add_67 = ((sub_17 * sub_20) + (sub_19 * sub_22)) + (sub_18 * sub_21);  // #605 #606 #607 #608 #609
                                    const float add_69 = ((sub_20 * sub_20) + (sub_22 * sub_22)) + (sub_21 * sub_21);  // #610 #611 #612 #613 #614
                                    const float den = (add_65 * add_69) - (add_67 * add_67);  // #615 #616 #617
                                    const float density = materials.load((tid_4 * 10) + 9);  // #619 #620 #621
                                    const float u0 = materials.load((tid_4 * 10) + 3);  // #623 #624 #625
                                    const float v0 = materials.load((tid_4 * 10) + 4);  // #627 #628 #629
                                    const float u1 = materials.load((tid_4 * 10) + 5);  // #631 #632 #633
                                    const float v1 = materials.load((tid_4 * 10) + 6);  // #635 #636 #637
                                    const float u2 = materials.load((tid_4 * 10) + 7);  // #639 #640 #641
                                    const float v2 = materials.load((tid_4 * 10) + 8);  // #643 #644 #645
                                    d00_state = add_65;  // #1776
                                    d01_state = add_67;  // #1777
                                    d11_state = add_69;  // #1778
                                    den_1_state = den;  // #1779
                                    density_1_state = density;  // #1780
                                    textured_state = true;  // #1781
                                    u0_1_state = u0;  // #1782
                                    u1_1_state = u1;  // #1783
                                    u2_1_state = u2;  // #1784
                                    v0_1_state = v0;  // #1785
                                    v1_1_state = v1;  // #1786
                                    v2_1_state = v2;  // #1787
                                } else {
                                    d00_state = d00_carry;  // #1788
                                    d01_state = d01_carry;  // #1789
                                    d11_state = d11_carry;  // #1790
                                    den_1_state = den_carry;  // #1791
                                    density_1_state = density_carry;  // #1792
                                    textured_state = textured_carry;  // #1793
                                    u0_1_state = u0_carry;  // #1794
                                    u1_1_state = u1_carry;  // #1795
                                    u2_1_state = u2_carry;  // #1796
                                    v0_1_state = v0_carry;  // #1797
                                    v1_1_state = v1_carry;  // #1798
                                    v2_1_state = v2_carry;  // #1799
                                }
                                const float d00 = (float)(d00_state);  // #1800
                                const float d01 = (float)(d01_state);  // #1801
                                const float d11 = (float)(d11_state);  // #1802
                                const float den_1 = (float)(den_1_state);  // #1803
                                const float density_1 = (float)(density_1_state);  // #1804
                                const bool textured = (bool)(textured_state);  // #1805
                                const float u0_1 = (float)(u0_1_state);  // #1806
                                const float u1_1 = (float)(u1_1_state);  // #1807
                                const float u2_1 = (float)(u2_1_state);  // #1808
                                const float v0_1 = (float)(v0_1_state);  // #1809
                                const float v1_1 = (float)(v1_1_state);  // #1810
                                const float v2_1 = (float)(v2_1_state);  // #1811
                                d00_1_state = d00;  // #1812
                                d01_1_state = d01;  // #1813
                                d11_1_state = d11;  // #1814
                                den_2_state = den_1;  // #1815
                                density_2_state = density_1;  // #1816
                                e0x_state = sub_17;  // #1817
                                e0y_state = sub_18;  // #1818
                                e0z_state = sub_19;  // #1819
                                e1x_state = sub_20;  // #1820
                                e1y_state = sub_21;  // #1821
                                e1z_state = sub_22;  // #1822
                                last_1_state = tid_4;  // #1823
                                nx_1_state = nx;  // #1824
                                ny_1_state = ny;  // #1825
                                nz_1_state = nz;  // #1826
                                ox_state = load_33;  // #1827
                                oy_state = load_34;  // #1828
                                oz_state = load_35;  // #1829
                                slot_3_state = slot_2;  // #1830
                                textured_1_state = textured;  // #1831
                                u0_2_state = u0_1;  // #1832
                                u1_2_state = u1_1;  // #1833
                                u2_2_state = u2_1;  // #1834
                                v0_2_state = v0_1;  // #1835
                                v1_2_state = v1_1;  // #1836
                                v2_2_state = v2_1;  // #1837
                            } else {
                                d00_1_state = d00_carry;  // #1838
                                d01_1_state = d01_carry;  // #1839
                                d11_1_state = d11_carry;  // #1840
                                den_2_state = den_carry;  // #1841
                                density_2_state = density_carry;  // #1842
                                e0x_state = e0x_carry;  // #1843
                                e0y_state = e0y_carry;  // #1844
                                e0z_state = e0z_carry;  // #1845
                                e1x_state = e1x_carry;  // #1846
                                e1y_state = e1y_carry;  // #1847
                                e1z_state = e1z_carry;  // #1848
                                last_1_state = last_carry;  // #1849
                                nx_1_state = nx_carry;  // #1850
                                ny_1_state = ny_carry;  // #1851
                                nz_1_state = nz_carry;  // #1852
                                ox_state = ox_carry;  // #1853
                                oy_state = oy_carry;  // #1854
                                oz_state = oz_carry;  // #1855
                                slot_3_state = slot_carry;  // #1856
                                textured_1_state = textured_carry;  // #1857
                                u0_2_state = u0_carry;  // #1858
                                u1_2_state = u1_carry;  // #1859
                                u2_2_state = u2_carry;  // #1860
                                v0_2_state = v0_carry;  // #1861
                                v1_2_state = v1_carry;  // #1862
                                v2_2_state = v2_carry;  // #1863
                            }
                            const float d00_1 = (float)(d00_1_state);  // #1864
                            const float d01_1 = (float)(d01_1_state);  // #1865
                            const float d11_1 = (float)(d11_1_state);  // #1866
                            const float den_2 = (float)(den_2_state);  // #1867
                            const float density_2 = (float)(density_2_state);  // #1868
                            const float e0x = (float)(e0x_state);  // #1869
                            const float e0y = (float)(e0y_state);  // #1870
                            const float e0z = (float)(e0z_state);  // #1871
                            const float e1x = (float)(e1x_state);  // #1872
                            const float e1y = (float)(e1y_state);  // #1873
                            const float e1z = (float)(e1z_state);  // #1874
                            const int32_t last_1 = (int32_t)(last_1_state);  // #1875
                            const float nx_1 = (float)(nx_1_state);  // #1876
                            const float ny_1 = (float)(ny_1_state);  // #1877
                            const float nz_1 = (float)(nz_1_state);  // #1878
                            const float ox = (float)(ox_state);  // #1879
                            const float oy = (float)(oy_state);  // #1880
                            const float oz = (float)(oz_state);  // #1881
                            const int32_t slot_3 = (int32_t)(slot_3_state);  // #1882
                            const bool textured_1 = (bool)(textured_1_state);  // #1883
                            const float u0_2 = (float)(u0_2_state);  // #1884
                            const float u1_2 = (float)(u1_2_state);  // #1885
                            const float u2_2 = (float)(u2_2_state);  // #1886
                            const float v0_2 = (float)(v0_2_state);  // #1887
                            const float v1_2 = (float)(v1_2_state);  // #1888
                            const float v2_2 = (float)(v2_2_state);  // #1889
                            normals.store(lane_2, (float)(nx_1));  // #653
                            normals.store(64 + lane_2, (float)(nz_1));  // #655 #656
                            normals.store(128 + lane_2, (float)(ny_1));  // #658 #659
                            if (slot_3 >= 0) {  // #660 #782
                                const int32_t pixel_1 = first + lane_2;  // #661
                                const int32_t x_3 = (ascrip::FloorMod<int32_t>(pixel_1, half_width_1) * 2) + mod_2;  // #662 #663 #664
                                const int32_t idiv_33 = pixel_1 / half_width_1;  // #2554
                                const int32_t idiv_34 = pixel_1 % half_width_1;  // #2555
                                const bool idiv_35 = idiv_34 != 0;  // #2556
                                const bool idiv_36 = pixel_1 < 0;  // #2557
                                const bool idiv_37 = half_width_1 < 0;  // #2558
                                const bool idiv_38 = idiv_36 != idiv_37;  // #2559
                                const bool idiv_39 = idiv_35 && idiv_38;  // #2560
                                const int32_t idiv_40 = (idiv_39) ? (1) : (0);  // #2561
                                const int32_t div_3 = idiv_33 - idiv_40;  // #665
                                const int32_t y_3 = (div_3 * 2) + div_2;  // #666 #667
                                const int32_t add_79 = (4 * lane_2) + (mod_2 * 2);  // #668 #669 #670
                                const Tensor<float, Position::UB> point_83 = raw_depth.as<float>()[((div_2 * 256) + add_79)];  // #671
                                const float z = point_83.load(0);  // #672
                                const float px = rays.load((view_1 * ray_count) + x_3) * z;  // #674 #675 #676 #677
                                const int32_t add_82 = (width + 1) + y_3;  // #678 #679
                                const float py = rays.load((view_1 * ray_count) + add_82) * z;  // #681 #682 #683 #684
                                const float x_4 = px * camera_cache.load(0);  // #686 #687
                                const float y_4 = py * camera_cache.load(1);  // #689 #690
                                const float depth_4 = z * camera_cache.load(2);  // #692 #693
                                const float sub_23 = (((x_4 + y_4) + depth_4) + camera_cache.load(3)) - ox;  // #694 #695 #697 #698 #699
                                const float x_5 = px * camera_cache.load(4);  // #701 #702
                                const float y_5 = py * camera_cache.load(5);  // #704 #705
                                const float depth_5 = z * camera_cache.load(6);  // #707 #708
                                const float sub_24 = (((x_5 + y_5) + depth_5) + camera_cache.load(7)) - oy;  // #709 #710 #712 #713 #714
                                const float x_6 = px * camera_cache.load(8);  // #716 #717
                                const float y_6 = py * camera_cache.load(9);  // #719 #720
                                const float depth_6 = z * camera_cache.load(10);  // #722 #723
                                const float sub_25 = (((x_6 + y_6) + depth_6) + camera_cache.load(11)) - oz;  // #724 #725 #727 #728 #729
                                const float cast_11 = (float)(0.3333333333333333f);  // #730
                                const float cast_12 = (float)(0.3333333333333333f);  // #731
                                const bool cmp_17 = den_2 > 1e-30f;  // #732
                                float w1_1_state = 0.0f;  // #1890
                                float w2_1_state = 0.0f;  // #1891
                                if (cmp_17) {  // #757
                                    const float add_94 = ((sub_23 * e0x) + (sub_25 * e0z)) + (sub_24 * e0y);  // #733 #734 #735 #736 #737
                                    const float add_96 = ((sub_23 * e1x) + (sub_25 * e1z)) + (sub_24 * e1y);  // #738 #739 #740 #741 #742
                                    const float w1 = min((float)(max((float)(((d11_1 * add_94) - (d01_1 * add_96)) / den_2), (float)(0.0f))), (float)(1.0f));  // #743 #744 #745 #746 #747 #748
                                    const float w2 = min((float)(max((float)(((d00_1 * add_96) - (d01_1 * add_94)) / den_2), (float)(0.0f))), (float)(1.0f));  // #749 #750 #751 #752 #753 #754
                                    w1_1_state = w1;  // #1892
                                    w2_1_state = w2;  // #1893
                                } else {
                                    w1_1_state = cast_11;  // #1894
                                    w2_1_state = cast_12;  // #1895
                                }
                                const float w1_1 = (float)(w1_1_state);  // #1896
                                const float w2_1 = (float)(w2_1_state);  // #1897
                                const float w0 = min((float)(max((float)((1.0f - w1_1) - w2_1), (float)(0.0f))), (float)(1.0f));  // #758 #759 #760 #761
                                uv.store(lane_2, (float)(((w0 * u0_2) + (w1_1 * u1_2)) + (w2_1 * u2_2)));  // #762 #763 #764 #765 #766 #768
                                uv.store(64 + lane_2, (float)(((w0 * v0_2) + (w1_1 * v1_2)) + (w2_1 * v2_2)));  // #775 #769 #770 #771 #772 #773 #776
                                rho.store(lane_2, (float)(max((float)((density_2 * z) / fx), (float)(1.0f))));  // #777 #778 #779 #781
                            }
                            background_1_state = background_carry;  // #1898
                            d00_2_state = d00_1;  // #1899
                            d01_2_state = d01_1;  // #1900
                            d11_2_state = d11_1;  // #1901
                            den_3_state = den_2;  // #1902
                            density_3_state = density_2;  // #1903
                            e0x_1_state = e0x;  // #1904
                            e0y_1_state = e0y;  // #1905
                            e0z_1_state = e0z;  // #1906
                            e1x_1_state = e1x;  // #1907
                            e1y_1_state = e1y;  // #1908
                            e1z_1_state = e1z;  // #1909
                            error_2_state = error_carry;  // #1910
                            last_2_state = last_1;  // #1911
                            nx_2_state = nx_1;  // #1912
                            ny_2_state = ny_1;  // #1913
                            nz_2_state = nz_1;  // #1914
                            ox_1_state = ox;  // #1915
                            oy_1_state = oy;  // #1916
                            oz_1_state = oz;  // #1917
                            slot_4_state = slot_3;  // #1918
                            textured_2_state = textured_1;  // #1919
                            u0_3_state = u0_2;  // #1920
                            u1_3_state = u1_2;  // #1921
                            u2_3_state = u2_2;  // #1922
                            v0_3_state = v0_2;  // #1923
                            v1_3_state = v1_2;  // #1924
                            v2_3_state = v2_2;  // #1925
                        } else {
                            const bool cmp_18 = tid_4 == 2147483647;  // #783
                            bool background_state = false;  // #1926
                            int32_t error_1_state = 0;  // #1927
                            if (cmp_18) {  // #786
                                background_state = true;  // #1928
                                error_1_state = error_carry;  // #1929
                            } else {
                                background_state = background_carry;  // #1930
                                error_1_state = 1;  // #1931
                            }
                            const bool background = (bool)(background_state);  // #1932
                            const int32_t error_1 = (int32_t)(error_1_state);  // #1933
                            background_1_state = background;  // #1934
                            d00_2_state = d00_carry;  // #1935
                            d01_2_state = d01_carry;  // #1936
                            d11_2_state = d11_carry;  // #1937
                            den_3_state = den_carry;  // #1938
                            density_3_state = density_carry;  // #1939
                            e0x_1_state = e0x_carry;  // #1940
                            e0y_1_state = e0y_carry;  // #1941
                            e0z_1_state = e0z_carry;  // #1942
                            e1x_1_state = e1x_carry;  // #1943
                            e1y_1_state = e1y_carry;  // #1944
                            e1z_1_state = e1z_carry;  // #1945
                            error_2_state = error_1;  // #1946
                            last_2_state = last_carry;  // #1947
                            nx_2_state = nx_carry;  // #1948
                            ny_2_state = ny_carry;  // #1949
                            nz_2_state = nz_carry;  // #1950
                            ox_1_state = ox_carry;  // #1951
                            oy_1_state = oy_carry;  // #1952
                            oz_1_state = oz_carry;  // #1953
                            slot_4_state = slot_carry;  // #1954
                            textured_2_state = textured_carry;  // #1955
                            u0_3_state = u0_carry;  // #1956
                            u1_3_state = u1_carry;  // #1957
                            u2_3_state = u2_carry;  // #1958
                            v0_3_state = v0_carry;  // #1959
                            v1_3_state = v1_carry;  // #1960
                            v2_3_state = v2_carry;  // #1961
                        }
                        const bool background_1 = (bool)(background_1_state);  // #1962
                        const float d00_2 = (float)(d00_2_state);  // #1963
                        const float d01_2 = (float)(d01_2_state);  // #1964
                        const float d11_2 = (float)(d11_2_state);  // #1965
                        const float den_3 = (float)(den_3_state);  // #1966
                        const float density_3 = (float)(density_3_state);  // #1967
                        const float e0x_1 = (float)(e0x_1_state);  // #1968
                        const float e0y_1 = (float)(e0y_1_state);  // #1969
                        const float e0z_1 = (float)(e0z_1_state);  // #1970
                        const float e1x_1 = (float)(e1x_1_state);  // #1971
                        const float e1y_1 = (float)(e1y_1_state);  // #1972
                        const float e1z_1 = (float)(e1z_1_state);  // #1973
                        const int32_t error_2 = (int32_t)(error_2_state);  // #1974
                        const int32_t last_2 = (int32_t)(last_2_state);  // #1975
                        const float nx_2 = (float)(nx_2_state);  // #1976
                        const float ny_2 = (float)(ny_2_state);  // #1977
                        const float nz_2 = (float)(nz_2_state);  // #1978
                        const float ox_1 = (float)(ox_1_state);  // #1979
                        const float oy_1 = (float)(oy_1_state);  // #1980
                        const float oz_1 = (float)(oz_1_state);  // #1981
                        const int32_t slot_4 = (int32_t)(slot_4_state);  // #1982
                        const bool textured_2 = (bool)(textured_2_state);  // #1983
                        const float u0_3 = (float)(u0_3_state);  // #1984
                        const float u1_3 = (float)(u1_3_state);  // #1985
                        const float u2_3 = (float)(u2_3_state);  // #1986
                        const float v0_3 = (float)(v0_3_state);  // #1987
                        const float v1_3 = (float)(v1_3_state);  // #1988
                        const float v2_3 = (float)(v2_3_state);  // #1989
                        background_2_state = background_1;  // #1990
                        d00_3_state = d00_2;  // #1991
                        d01_3_state = d01_2;  // #1992
                        d11_3_state = d11_2;  // #1993
                        den_4_state = den_3;  // #1994
                        density_4_state = density_3;  // #1995
                        e0x_2_state = e0x_1;  // #1996
                        e0y_2_state = e0y_1;  // #1997
                        e0z_2_state = e0z_1;  // #1998
                        e1x_2_state = e1x_1;  // #1999
                        e1y_2_state = e1y_1;  // #2000
                        e1z_2_state = e1z_1;  // #2001
                        error_3_state = error_2;  // #2002
                        last_3_state = last_2;  // #2003
                        nx_3_state = nx_2;  // #2004
                        ny_3_state = ny_2;  // #2005
                        nz_3_state = nz_2;  // #2006
                        ox_2_state = ox_1;  // #2007
                        oy_2_state = oy_1;  // #2008
                        oz_2_state = oz_1;  // #2009
                        slot_5_state = slot_4;  // #2010
                        textured_3_state = textured_2;  // #2011
                        u0_4_state = u0_3;  // #2012
                        u1_4_state = u1_3;  // #2013
                        u2_4_state = u2_3;  // #2014
                        v0_4_state = v0_3;  // #2015
                        v1_4_state = v1_3;  // #2016
                        v2_4_state = v2_3;  // #2017
                    }
                    const bool background_2 = (bool)(background_2_state);  // #2019
                    const int32_t error_3 = (int32_t)(error_3_state);  // #2020
                    const bool textured_3 = (bool)(textured_3_state);  // #2021
                    const int32_t shade_error = shade_error_carry | error_3;  // #792
                    PipeBarrier<PIPE_ALL>();  // #793
                    if (textured_3) {  // #801
                        SetMaskCount();  // #794
                        SetVectorMask(64);  // #794
                        vln(rho.ptr(), rho.ptr(), (uint8_t)(1), (uint16_t)1, (uint16_t)1, (uint8_t)0, (uint8_t)0);  // #794
                        SetMaskNorm();  // #794
                        ResetMask();  // #794
                        PipeBarrier<PIPE_V>();  // #795
                        SetMaskCount();  // #796
                        SetVectorMask(64);  // #796
                        vmuls(rho.ptr(), rho.ptr(), (float)(1.4426950408889634f), (uint8_t)(1), (uint16_t)1, (uint16_t)1, (uint16_t)0, (uint16_t)0);  // #796
                        SetMaskNorm();  // #796
                        ResetMask();  // #796
                        PipeBarrier<PIPE_V>();  // #797
                        SetMaskCount();  // #798
                        SetVectorMask(64);  // #798
                        vadds(rho.ptr(), rho.ptr(), (float)(load_4), (uint8_t)(1), (uint16_t)1, (uint16_t)1, (uint16_t)0, (uint16_t)0);  // #798
                        SetMaskNorm();  // #798
                        ResetMask();  // #798
                        PipeBarrier<PIPE_V>();  // #799
                        SetMaskCount();  // #800
                        SetVectorMask(64);  // #800
                        vconv_f322s32r(lod.ptr(), rho.ptr(), (uint8_t)(1), (uint16_t)1, (uint16_t)1, (uint16_t)8, (uint16_t)8);  // #800
                        SetMaskNorm();  // #800
                        ResetMask();  // #800
                    }
                    const Tensor<float, Position::UB> view_55 = light_work;  // #802
                    const Tensor<float, Position::UB> view_56 = normals;  // #803
                    const Tensor<float, Position::UB> view_57 = normals;  // #804
                    SetMaskCount();  // #805
                    SetVectorMask(64);  // #805
                    vmul(view_55.ptr(), view_56.ptr(), view_57.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #805
                    SetMaskNorm();  // #805
                    ResetMask();  // #805
                    const Tensor<float, Position::UB> view_58 = light_work[64];  // #806
                    const Tensor<float, Position::UB> view_59 = normals[64];  // #807
                    const Tensor<float, Position::UB> view_60 = normals[64];  // #808
                    PipeBarrier<PIPE_V>();  // c220: V-V hazard #809
                    SetMaskCount();  // #809
                    SetVectorMask(64);  // #809
                    vmul(view_58.ptr(), view_59.ptr(), view_60.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #809
                    SetMaskNorm();  // #809
                    ResetMask();  // #809
                    const Tensor<float, Position::UB> view_61 = light_work[128];  // #810
                    const Tensor<float, Position::UB> view_62 = normals[128];  // #811
                    const Tensor<float, Position::UB> view_63 = normals[128];  // #812
                    PipeBarrier<PIPE_V>();  // c220: V-V hazard #813
                    SetMaskCount();  // #813
                    SetVectorMask(64);  // #813
                    vmul(view_61.ptr(), view_62.ptr(), view_63.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #813
                    SetMaskNorm();  // #813
                    ResetMask();  // #813
                    PipeBarrier<PIPE_V>();  // #814
                    const Tensor<float, Position::UB> view_64 = light_work;  // #815
                    const Tensor<float, Position::UB> view_65 = light_work[64];  // #816
                    SetMaskCount();  // #817
                    SetVectorMask(64);  // #817
                    vadd(factors.ptr(), view_64.ptr(), view_65.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #817
                    SetMaskNorm();  // #817
                    ResetMask();  // #817
                    PipeBarrier<PIPE_V>();  // #818
                    const Tensor<float, Position::UB> view_66 = light_work[128];  // #819
                    SetMaskCount();  // #820
                    SetVectorMask(64);  // #820
                    vadd(factors.ptr(), factors.ptr(), view_66.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #820
                    SetMaskNorm();  // #820
                    ResetMask();  // #820
                    PipeBarrier<PIPE_V>();  // #821
                    SetMaskCount();  // #822
                    SetVectorMask(64);  // #822
                    vsqrt(factors.ptr(), factors.ptr(), (uint8_t)(1), (uint16_t)1, (uint16_t)1, (uint8_t)0, (uint8_t)0);  // #822
                    SetMaskNorm();  // #822
                    ResetMask();  // #822
                    PipeBarrier<PIPE_V>();  // #823
                    SetMaskCount();  // #824
                    SetVectorMask(64);  // #824
                    vmaxs(factors.ptr(), factors.ptr(), (float)(1e-12f), (uint8_t)(1), (uint16_t)1, (uint16_t)1, (uint8_t)0, (uint8_t)0, false, false);  // #824
                    SetMaskNorm();  // #824
                    ResetMask();  // #824
                    PipeBarrier<PIPE_V>();  // #825
                    const Tensor<float, Position::UB> view_67 = unit;  // #826
                    const Tensor<float, Position::UB> view_68 = normals;  // #827
                    SetMaskCount();  // #828
                    SetVectorMask(64);  // #828
                    vdiv(view_67.ptr(), view_68.ptr(), factors.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #828
                    SetMaskNorm();  // #828
                    ResetMask();  // #828
                    const Tensor<float, Position::UB> view_69 = unit[64];  // #829
                    const Tensor<float, Position::UB> view_70 = normals[64];  // #830
                    PipeBarrier<PIPE_V>();  // c220: V-V hazard #831
                    SetMaskCount();  // #831
                    SetVectorMask(64);  // #831
                    vdiv(view_69.ptr(), view_70.ptr(), factors.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #831
                    SetMaskNorm();  // #831
                    ResetMask();  // #831
                    const Tensor<float, Position::UB> view_71 = unit[128];  // #832
                    const Tensor<float, Position::UB> view_72 = normals[128];  // #833
                    PipeBarrier<PIPE_V>();  // c220: V-V hazard #834
                    SetMaskCount();  // #834
                    SetVectorMask(64);  // #834
                    vdiv(view_71.ptr(), view_72.ptr(), factors.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #834
                    SetMaskNorm();  // #834
                    ResetMask();  // #834
                    PipeBarrier<PIPE_V>();  // #835
                    const Tensor<float, Position::UB> view_73 = light_work;  // #836
                    const Tensor<float, Position::UB> view_74 = unit;  // #837
                    SetMaskCount();  // #838
                    SetVectorMask(64);  // #838
                    vmuls(view_73.ptr(), view_74.ptr(), (float)(light_x), (uint8_t)(1), (uint16_t)1, (uint16_t)1, (uint16_t)0, (uint16_t)0);  // #838
                    SetMaskNorm();  // #838
                    ResetMask();  // #838
                    const Tensor<float, Position::UB> view_75 = light_work[64];  // #839
                    const Tensor<float, Position::UB> view_76 = unit[64];  // #840
                    PipeBarrier<PIPE_V>();  // c220: V-V hazard #841
                    SetMaskCount();  // #841
                    SetVectorMask(64);  // #841
                    vmuls(view_75.ptr(), view_76.ptr(), (float)(light_z), (uint8_t)(1), (uint16_t)1, (uint16_t)1, (uint16_t)0, (uint16_t)0);  // #841
                    SetMaskNorm();  // #841
                    ResetMask();  // #841
                    const Tensor<float, Position::UB> view_77 = light_work[128];  // #842
                    const Tensor<float, Position::UB> view_78 = unit[128];  // #843
                    PipeBarrier<PIPE_V>();  // c220: V-V hazard #844
                    SetMaskCount();  // #844
                    SetVectorMask(64);  // #844
                    vmuls(view_77.ptr(), view_78.ptr(), (float)(light_y), (uint8_t)(1), (uint16_t)1, (uint16_t)1, (uint16_t)0, (uint16_t)0);  // #844
                    SetMaskNorm();  // #844
                    ResetMask();  // #844
                    PipeBarrier<PIPE_V>();  // #845
                    const Tensor<float, Position::UB> view_79 = light_work;  // #846
                    const Tensor<float, Position::UB> view_80 = light_work[64];  // #847
                    SetMaskCount();  // #848
                    SetVectorMask(64);  // #848
                    vadd(factors.ptr(), view_79.ptr(), view_80.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #848
                    SetMaskNorm();  // #848
                    ResetMask();  // #848
                    PipeBarrier<PIPE_V>();  // #849
                    const Tensor<float, Position::UB> view_81 = light_work[128];  // #850
                    SetMaskCount();  // #851
                    SetVectorMask(64);  // #851
                    vadd(factors.ptr(), factors.ptr(), view_81.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #851
                    SetMaskNorm();  // #851
                    ResetMask();  // #851
                    PipeBarrier<PIPE_V>();  // #852
                    SetMaskCount();  // #853
                    SetVectorMask(64);  // #853
                    vabs(factors.ptr(), factors.ptr(), (uint8_t)(1), (uint16_t)1, (uint16_t)1, (uint8_t)0, (uint8_t)0);  // #853
                    SetMaskNorm();  // #853
                    ResetMask();  // #853
                    PipeBarrier<PIPE_V>();  // #854
                    SetMaskCount();  // #855
                    SetVectorMask(64);  // #855
                    vmuls(factors.ptr(), factors.ptr(), (float)(0.7f), (uint8_t)(1), (uint16_t)1, (uint16_t)1, (uint16_t)0, (uint16_t)0);  // #855
                    SetMaskNorm();  // #855
                    ResetMask();  // #855
                    PipeBarrier<PIPE_V>();  // #856
                    SetMaskCount();  // #857
                    SetVectorMask(64);  // #857
                    vadds(factors.ptr(), factors.ptr(), (float)(0.3f), (uint8_t)(1), (uint16_t)1, (uint16_t)1, (uint16_t)0, (uint16_t)0);  // #857
                    SetMaskNorm();  // #857
                    ResetMask();  // #857
                    PipeBarrier<PIPE_V>();  // #858
                    PipeBarrier<PIPE_ALL>();  // #859
                    const int32_t mod_4 = sample & 1;  // #860
                    const int32_t div_7 = sample / 2;  // #861
                    const float zero_1 = (float)(0.0f);  // #870
                    float base_b_3_state = zero_1;  // #2022
                    float base_g_3_state = zero_1;  // #2023
                    float base_r_3_state = zero_1;  // #2024
                    int64_t count_5_state = 1LL;  // #2025
                    int64_t height_5_state = 1LL;  // #2026
                    int32_t invalid_10_state = 0;  // #2027
                    int32_t last_9_state = -1;  // #2028
                    int64_t mip_5_state = -1LL;  // #2029
                    int64_t offset_8_state = 0LL;  // #2030
                    int32_t slot_11_state = -1;  // #2031
                    int64_t width_6_state = 1LL;  // #2032
                    for (int32_t lane_3 = 0; lane_3 < valid; lane_3 += 1) {  // #2503
                        const float base_b_carry = (float)(base_b_3_state);  // #2033
                        const float base_g_carry = (float)(base_g_3_state);  // #2034
                        const float base_r_carry = (float)(base_r_3_state);  // #2035
                        const int64_t count_carry = (int64_t)(count_5_state);  // #2036
                        const int64_t height_carry = (int64_t)(height_5_state);  // #2037
                        const int32_t invalid_carry = (int32_t)(invalid_10_state);  // #2038
                        const int32_t last_carry_1 = (int32_t)(last_9_state);  // #2039
                        const int64_t mip_carry = (int64_t)(mip_5_state);  // #2040
                        const int64_t offset_carry = (int64_t)(offset_8_state);  // #2041
                        const int32_t slot_carry_1 = (int32_t)(slot_11_state);  // #2042
                        const int64_t width_carry = (int64_t)(width_6_state);  // #2043
                        const int32_t add_102 = (2 * lane_3) + mod_4;  // #871 #872
                        const int32_t tid_5 = ids.load((div_7 * 128) + add_102);  // #874 #875 #876
                        const bool cmp_19 = tid_5 >= 0;  // #877
                        bool choice_2_state = false;  // #2044
                        if (cmp_19) {  // #881
                            choice_2_state = tid_5 < triangle_count;  // #878 #2045
                        } else {
                            choice_2_state = false;  // #2046
                        }
                        const bool choice_2 = (bool)(choice_2_state);  // #2047
                        float base_b_2_state = 0.0f;  // #2048
                        float base_g_2_state = 0.0f;  // #2049
                        float base_r_2_state = 0.0f;  // #2050
                        int64_t count_4_state = 0LL;  // #2051
                        int64_t height_4_state = 0LL;  // #2052
                        int32_t invalid_9_state = 0;  // #2053
                        int32_t last_8_state = 0;  // #2054
                        int64_t mip_4_state = 0LL;  // #2055
                        int64_t offset_7_state = 0LL;  // #2056
                        int32_t slot_10_state = 0;  // #2057
                        int64_t width_5_state = 0LL;  // #2058
                        if (choice_2) {  // #1512
                            const bool cmp_21 = tid_5 != last_carry_1;  // #882
                            float base_b_1_state = 0.0f;  // #2059
                            float base_g_1_state = 0.0f;  // #2060
                            float base_r_1_state = 0.0f;  // #2061
                            int64_t count_2_state = 0LL;  // #2062
                            int32_t last_5_state = 0;  // #2063
                            int32_t slot_8_state = 0;  // #2064
                            if (cmp_21) {  // #908
                                const int32_t slot_7 = texture_ids.load(tid_5);  // #884
                                const float base_r = materials.load(tid_5 * 10);  // #886 #887
                                const float base_g = materials.load((tid_5 * 10) + 1);  // #889 #890 #891
                                const float base_b = materials.load((tid_5 * 10) + 2);  // #893 #894 #895
                                const bool cmp_22 = slot_7 >= 0;  // #896
                                bool choice_3_state = false;  // #2065
                                if (cmp_22) {  // #900
                                    choice_3_state = slot_7 < slot_count;  // #897 #2066
                                } else {
                                    choice_3_state = false;  // #2067
                                }
                                const bool choice_3 = (bool)(choice_3_state);  // #2068
                                int64_t count_1_state = 0LL;  // #2069
                                if (choice_3) {  // #905
                                    count_1_state = level_counts.load(slot_7);  // #902 #2070
                                } else {
                                    count_1_state = count_carry;  // #2071
                                }
                                const int64_t count_1 = (int64_t)(count_1_state);  // #2072
                                base_b_1_state = base_b;  // #2073
                                base_g_1_state = base_g;  // #2074
                                base_r_1_state = base_r;  // #2075
                                count_2_state = count_1;  // #2076
                                last_5_state = tid_5;  // #2077
                                slot_8_state = slot_7;  // #2078
                            } else {
                                base_b_1_state = base_b_carry;  // #2079
                                base_g_1_state = base_g_carry;  // #2080
                                base_r_1_state = base_r_carry;  // #2081
                                count_2_state = count_carry;  // #2082
                                last_5_state = last_carry_1;  // #2083
                                slot_8_state = slot_carry_1;  // #2084
                            }
                            const float base_b_1 = (float)(base_b_1_state);  // #2085
                            const float base_g_1 = (float)(base_g_1_state);  // #2086
                            const float base_r_1 = (float)(base_r_1_state);  // #2087
                            const int64_t count_2 = (int64_t)(count_2_state);  // #2088
                            const int32_t last_5 = (int32_t)(last_5_state);  // #2089
                            const int32_t slot_8 = (int32_t)(slot_8_state);  // #2090
                            const float cast_17 = (float)(1.0f);  // #909
                            const float cast_18 = (float)(1.0f);  // #910
                            const float cast_19 = (float)(1.0f);  // #911
                            const bool cmp_24 = slot_8 >= 0;  // #912
                            float blue_10_state = 0.0f;  // #2091
                            float green_10_state = 0.0f;  // #2092
                            int64_t height_3_state = 0LL;  // #2093
                            int32_t invalid_8_state = 0;  // #2094
                            int64_t mip_3_state = 0LL;  // #2095
                            int64_t offset_6_state = 0LL;  // #2096
                            float red_10_state = 0.0f;  // #2097
                            int64_t width_4_state = 0LL;  // #2098
                            if (cmp_24) {  // #1498
                                const bool cmp_25 = slot_8 < slot_count;  // #913
                                float blue_9_state = 0.0f;  // #2099
                                float green_9_state = 0.0f;  // #2100
                                int64_t height_2_state = 0LL;  // #2101
                                int32_t invalid_7_state = 0;  // #2102
                                int64_t mip_2_state = 0LL;  // #2103
                                int64_t offset_5_state = 0LL;  // #2104
                                float red_9_state = 0.0f;  // #2105
                                int64_t width_3_state = 0LL;  // #2106
                                if (cmp_25) {  // #1495
                                    const int64_t lev = Min(Max(lod.load(lane_3), 0), count_2 - 1LL);  // #915 #916 #917 #918
                                    const int64_t index = (slot_8 * mip_stride) + lev;  // #919 #920
                                    const bool cmp_26 = index != mip_carry;  // #921
                                    int64_t height_1_state = 0LL;  // #2107
                                    int64_t mip_1_state = 0LL;  // #2108
                                    int64_t offset_4_state = 0LL;  // #2109
                                    int64_t width_2_state = 0LL;  // #2110
                                    if (cmp_26) {  // #930
                                        const int64_t width_1 = mip_widths.load(index);  // #923
                                        const int64_t height = mip_heights.load(index);  // #925
                                        const int64_t offset_3 = mip_offsets.load(index);  // #927
                                        height_1_state = height;  // #2111
                                        mip_1_state = index;  // #2112
                                        offset_4_state = offset_3;  // #2113
                                        width_2_state = width_1;  // #2114
                                    } else {
                                        height_1_state = height_carry;  // #2115
                                        mip_1_state = mip_carry;  // #2116
                                        offset_4_state = offset_carry;  // #2117
                                        width_2_state = width_carry;  // #2118
                                    }
                                    const int64_t height_1 = (int64_t)(height_1_state);  // #2119
                                    const int64_t mip_1 = (int64_t)(mip_1_state);  // #2120
                                    const int64_t offset_4 = (int64_t)(offset_4_state);  // #2121
                                    const int64_t width_2 = (int64_t)(width_2_state);  // #2122
                                    const float load_59 = uv.load(lane_3);  // #932
                                    const float residual = load_59 - load_59;  // #933
                                    const bool cmp_27 = load_59 > -8388608.0f;  // #934
                                    bool choice_4_state = false;  // #2123
                                    if (cmp_27) {  // #938
                                        choice_4_state = load_59 < 8388608.0f;  // #935 #2124
                                    } else {
                                        choice_4_state = false;  // #2125
                                    }
                                    const bool choice_4 = (bool)(choice_4_state);  // #2126
                                    float u_state = 0.0f;  // #2127
                                    if (choice_4) {  // #950
                                        const int32_t i = (int32_t)(load_59);  // #939
                                        const bool cmp_29 = (float)(i) > load_59;  // #940 #941
                                        int32_t i_2_state = 0;  // #2128
                                        if (cmp_29) {  // #945
                                            i_2_state = i - 1;  // #942 #2129
                                        } else {
                                            i_2_state = i;  // #2130
                                        }
                                        const int32_t i_2 = (int32_t)(i_2_state);  // #2131
                                        u_state = load_59 - (float)(i_2);  // #946 #947 #2132
                                    } else {
                                        u_state = residual;  // #2133
                                    }
                                    const float u = (float)(u_state);  // #2134
                                    const float load_60 = uv.load(64 + lane_3);  // #952 #953
                                    const float residual_2 = load_60 - load_60;  // #954
                                    const bool cmp_30 = load_60 > -8388608.0f;  // #955
                                    bool choice_5_state = false;  // #2135
                                    if (cmp_30) {  // #959
                                        choice_5_state = load_60 < 8388608.0f;  // #956 #2136
                                    } else {
                                        choice_5_state = false;  // #2137
                                    }
                                    const bool choice_5 = (bool)(choice_5_state);  // #2138
                                    float v_state = 0.0f;  // #2139
                                    if (choice_5) {  // #971
                                        const int32_t i_3 = (int32_t)(load_60);  // #960
                                        const bool cmp_32 = (float)(i_3) > load_60;  // #961 #962
                                        int32_t i_5_state = 0;  // #2140
                                        if (cmp_32) {  // #966
                                            i_5_state = i_3 - 1;  // #963 #2141
                                        } else {
                                            i_5_state = i_3;  // #2142
                                        }
                                        const int32_t i_5 = (int32_t)(i_5_state);  // #2143
                                        v_state = load_60 - (float)(i_5);  // #967 #968 #2144
                                    } else {
                                        v_state = residual_2;  // #2145
                                    }
                                    const float v = (float)(v_state);  // #2146
                                    const bool cmp_33 = flip_v != 0;  // #972
                                    float v_2_state = 0.0f;  // #2147
                                    if (cmp_33) {  // #976
                                        v_2_state = 1.0f - v;  // #973 #2148
                                    } else {
                                        v_2_state = v;  // #2149
                                    }
                                    const float v_2 = (float)(v_2_state);  // #2150
                                    const bool cmp_34 = width_2 > 0LL;  // #977
                                    bool choice_11_state = false;  // #2151
                                    if (cmp_34) {  // #1004
                                        const bool cmp_35 = height_1 > 0LL;  // #978
                                        bool choice_10_state = false;  // #2152
                                        if (cmp_35) {  // #1001
                                            const bool cmp_36 = width_2 <= 1365LL;  // #979
                                            bool choice_9_state = false;  // #2153
                                            if (cmp_36) {  // #998
                                                const bool cmp_37 = height_1 <= 1365LL;  // #980
                                                bool choice_8_state = false;  // #2154
                                                if (cmp_37) {  // #995
                                                    const int64_t mul_125 = width_2 * height_1;  // #981
                                                    const bool cmp_38 = mul_125 <= 1365LL;  // #982
                                                    bool choice_7_state = false;  // #2155
                                                    if (cmp_38) {  // #992
                                                        const bool cmp_39 = offset_4 >= 0LL;  // #983
                                                        bool choice_6_state = false;  // #2156
                                                        if (cmp_39) {  // #989
                                                            choice_6_state = (offset_4 + mul_125) <= texels;  // #985 #986 #2157
                                                        } else {
                                                            choice_6_state = false;  // #2158
                                                        }
                                                        choice_7_state = (bool)(choice_6_state);  // #2159 #2160
                                                    } else {
                                                        choice_7_state = false;  // #2161
                                                    }
                                                    choice_8_state = (bool)(choice_7_state);  // #2162 #2163
                                                } else {
                                                    choice_8_state = false;  // #2164
                                                }
                                                choice_9_state = (bool)(choice_8_state);  // #2165 #2166
                                            } else {
                                                choice_9_state = false;  // #2167
                                            }
                                            choice_10_state = (bool)(choice_9_state);  // #2168 #2169
                                        } else {
                                            choice_10_state = false;  // #2170
                                        }
                                        choice_11_state = (bool)(choice_10_state);  // #2171 #2172
                                    } else {
                                        choice_11_state = false;  // #2173
                                    }
                                    const bool choice_11 = (bool)(choice_11_state);  // #2174
                                    float blue_8_state = 0.0f;  // #2175
                                    float green_8_state = 0.0f;  // #2176
                                    int32_t invalid_5_state = 0;  // #2177
                                    float red_8_state = 0.0f;  // #2178
                                    if (choice_11) {  // #1491
                                        const int64_t count_3 = width_2 * height_1;  // #1005
                                        const int32_t slot_9 = (int32_t)(mip_1 & 1LL);  // #1006 #1007
                                        if (cache_keys.load(slot_9) != mip_1) {  // #1009 #1010 #1021
                                            const int64_t length_2 = 3LL * count_3;  // #1011
                                            const int64_t begin = 3LL * offset_4;  // #1012
                                            const Tensor<float, Position::UB> view_82 = atlas_cache[(slot_9 * 4096)];  // #1013
                                            const GMTensor<float> view_83 = atlas[begin];  // #1016 #1014 #1015
                                            gm_to_ub_pad(view_82, view_83, 1, length_2 * 4, 0, 0);  // #2521 #1017
                                            cache_keys.store(slot_9, (int64_t)(mip_1));  // #1019
                                            PipeBarrier<PIPE_ALL>();  // #1020
                                        }
                                        const float red = (float)(0.0f);  // #1023
                                        const float green = (float)(0.0f);  // #1024
                                        const float blue = (float)(0.0f);  // #1025
                                        const bool cmp_42 = u >= 0.0f;  // #1026
                                        bool choice_20_state = false;  // #2179
                                        if (cmp_42) {  // #1063
                                            const bool cmp_43 = u <= 1.0f;  // #1027
                                            bool choice_19_state = false;  // #2180
                                            if (cmp_43) {  // #1060
                                                const bool cmp_44 = v_2 >= 0.0f;  // #1028
                                                bool choice_18_state = false;  // #2181
                                                if (cmp_44) {  // #1057
                                                    const bool cmp_45 = v_2 <= 1.0f;  // #1029
                                                    bool choice_17_state = false;  // #2182
                                                    if (cmp_45) {  // #1054
                                                        const bool cmp_46 = width_2 > 0LL;  // #1030
                                                        bool choice_16_state = false;  // #2183
                                                        if (cmp_46) {  // #1051
                                                            const bool cmp_47 = height_1 > 0LL;  // #1031
                                                            bool choice_15_state = false;  // #2184
                                                            if (cmp_47) {  // #1048
                                                                const bool cmp_48 = width_2 < 2147483648LL;  // #1032
                                                                bool choice_14_state = false;  // #2185
                                                                if (cmp_48) {  // #1045
                                                                    const bool cmp_49 = height_1 < 2147483648LL;  // #1033
                                                                    bool choice_13_state = false;  // #2186
                                                                    if (cmp_49) {  // #1042
                                                                        const bool cmp_50 = (width_2 * height_1) < 2147483648LL;  // #1034 #1035
                                                                        bool choice_12_state = false;  // #2187
                                                                        if (cmp_50) {  // #1039
                                                                            choice_12_state = 0LL < count_3;  // #1036 #2188
                                                                        } else {
                                                                            choice_12_state = false;  // #2189
                                                                        }
                                                                        choice_13_state = (bool)(choice_12_state);  // #2190 #2191
                                                                    } else {
                                                                        choice_13_state = false;  // #2192
                                                                    }
                                                                    choice_14_state = (bool)(choice_13_state);  // #2193 #2194
                                                                } else {
                                                                    choice_14_state = false;  // #2195
                                                                }
                                                                choice_15_state = (bool)(choice_14_state);  // #2196 #2197
                                                            } else {
                                                                choice_15_state = false;  // #2198
                                                            }
                                                            choice_16_state = (bool)(choice_15_state);  // #2199 #2200
                                                        } else {
                                                            choice_16_state = false;  // #2201
                                                        }
                                                        choice_17_state = (bool)(choice_16_state);  // #2202 #2203
                                                    } else {
                                                        choice_17_state = false;  // #2204
                                                    }
                                                    choice_18_state = (bool)(choice_17_state);  // #2205 #2206
                                                } else {
                                                    choice_18_state = false;  // #2207
                                                }
                                                choice_19_state = (bool)(choice_18_state);  // #2208 #2209
                                            } else {
                                                choice_19_state = false;  // #2210
                                            }
                                            choice_20_state = (bool)(choice_19_state);  // #2211 #2212
                                        } else {
                                            choice_20_state = false;  // #2213
                                        }
                                        const bool choice_20 = (bool)(choice_20_state);  // #2214
                                        float blue_3_state = 0.0f;  // #2215
                                        float green_3_state = 0.0f;  // #2216
                                        int32_t invalid_2_state = 0;  // #2217
                                        float red_3_state = 0.0f;  // #2218
                                        if (choice_20) {  // #1265
                                            const float x_7 = (u * (float)(width_2)) - 0.5f;  // #1064 #1065 #1066
                                            const float y_7 = (v_2 * (float)(height_1)) - 0.5f;  // #1067 #1068 #1069
                                            const int64_t truncated = (int64_t)(x_7);  // #1070
                                            const bool cmp_52 = (float)(truncated) > x_7;  // #1071 #1072
                                            int64_t x0_state = 0LL;  // #2219
                                            if (cmp_52) {  // #1076
                                                x0_state = truncated - 1LL;  // #1073 #2220
                                            } else {
                                                x0_state = truncated;  // #2221
                                            }
                                            const int64_t x0 = (int64_t)(x0_state);  // #2222
                                            const int64_t truncated_2 = (int64_t)(y_7);  // #1077
                                            const bool cmp_53 = (float)(truncated_2) > y_7;  // #1078 #1079
                                            int64_t y0_state = 0LL;  // #2223
                                            if (cmp_53) {  // #1083
                                                y0_state = truncated_2 - 1LL;  // #1080 #2224
                                            } else {
                                                y0_state = truncated_2;  // #2225
                                            }
                                            const int64_t y0_ = (int64_t)(y0_state);  // #2226
                                            const float ax = x_7 - (float)(x0);  // #1084 #1085
                                            const float ay = y_7 - (float)(y0_);  // #1086 #1087
                                            const bool cmp_54 = x0 < 0LL;  // #1091
                                            int64_t xa_state = 0LL;  // #2227
                                            if (cmp_54) {  // #1100
                                                xa_state = x0 + width_2;  // #1092 #2228
                                            } else {
                                                const bool cmp_55 = x0 >= width_2;  // #1093
                                                int64_t result_3_state = 0LL;  // #2229
                                                if (cmp_55) {  // #1097
                                                    result_3_state = x0 - width_2;  // #1094 #2230
                                                } else {
                                                    result_3_state = x0;  // #2231
                                                }
                                                xa_state = (int64_t)(result_3_state);  // #2232 #2233
                                            }
                                            const int64_t xa = (int64_t)(xa_state);  // #2234
                                            const int64_t add_109 = x0 + 1LL;  // #1101
                                            const bool cmp_56 = add_109 < 0LL;  // #1105
                                            int64_t xb_state = 0LL;  // #2235
                                            if (cmp_56) {  // #1114
                                                xb_state = add_109 + width_2;  // #1106 #2236
                                            } else {
                                                const bool cmp_57 = add_109 >= width_2;  // #1107
                                                int64_t result_7_state = 0LL;  // #2237
                                                if (cmp_57) {  // #1111
                                                    result_7_state = add_109 - width_2;  // #1108 #2238
                                                } else {
                                                    result_7_state = add_109;  // #2239
                                                }
                                                xb_state = (int64_t)(result_7_state);  // #2240 #2241
                                            }
                                            const int64_t xb = (int64_t)(xb_state);  // #2242
                                            const bool cmp_58 = y0_ < 0LL;  // #1118
                                            int64_t ya_state = 0LL;  // #2243
                                            if (cmp_58) {  // #1127
                                                ya_state = y0_ + height_1;  // #1119 #2244
                                            } else {
                                                const bool cmp_59 = y0_ >= height_1;  // #1120
                                                int64_t result_11_state = 0LL;  // #2245
                                                if (cmp_59) {  // #1124
                                                    result_11_state = y0_ - height_1;  // #1121 #2246
                                                } else {
                                                    result_11_state = y0_;  // #2247
                                                }
                                                ya_state = (int64_t)(result_11_state);  // #2248 #2249
                                            }
                                            const int64_t ya = (int64_t)(ya_state);  // #2250
                                            const int64_t add_npub = y0_ + 1LL;  // #1128
                                            const bool cmp_60 = add_npub < 0LL;  // #1132
                                            int64_t yb_state = 0LL;  // #2251
                                            if (cmp_60) {  // #1141
                                                yb_state = add_npub + height_1;  // #1133 #2252
                                            } else {
                                                const bool cmp_61 = add_npub >= height_1;  // #1134
                                                int64_t result_15_state = 0LL;  // #2253
                                                if (cmp_61) {  // #1138
                                                    result_15_state = add_npub - height_1;  // #1135 #2254
                                                } else {
                                                    result_15_state = add_npub;  // #2255
                                                }
                                                yb_state = (int64_t)(result_15_state);  // #2256 #2257
                                            }
                                            const int64_t yb = (int64_t)(yb_state);  // #2258
                                            const int64_t last_6 = (Max(ya, yb) * width_2) + Max(xa, xb);  // #1142 #1143 #1145 #1146
                                            const bool cmp_62 = last_6 < count_3;  // #1147
                                            float blue_2_state = 0.0f;  // #2259
                                            float green_2_state = 0.0f;  // #2260
                                            int32_t invalid_1_state = 0;  // #2261
                                            float red_2_state = 0.0f;  // #2262
                                            if (cmp_62) {  // #1262
                                                const int64_t mul_131 = ya * width_2;  // #1148
                                                const int64_t i00 = 3LL * (mul_131 + xa);  // #1150 #1151
                                                const int64_t i01 = 3LL * (mul_131 + xb);  // #1154 #1155
                                                const int64_t mul_133 = yb * width_2;  // #1156
                                                const int64_t i10 = 3LL * (mul_133 + xa);  // #1158 #1159
                                                const int64_t i11 = 3LL * (mul_133 + xb);  // #1162 #1163
                                                const float p00 = atlas_cache.load((slot_9 * 4096) + i00);  // #1166 #1167 #1168
                                                const float p01 = atlas_cache.load((slot_9 * 4096) + i01);  // #1171 #1172 #1173
                                                const float p10 = atlas_cache.load((slot_9 * 4096) + i10);  // #1176 #1177 #1178
                                                const float p11 = atlas_cache.load((slot_9 * 4096) + i11);  // #1181 #1182 #1183
                                                const float red_1 = (((p00 * (1.0f - ax)) + (p01 * ax)) * (1.0f - ay)) + (((p10 * (1.0f - ax)) + (p11 * ax)) * ay);  // #1184 #1185 #1186 #1187 #1188 #1189 #1190 #1191 #1192 #1193 #1194 #1195
                                                const int64_t add_130 = i00 + 1LL;  // #1196
                                                const float p00_1 = atlas_cache.load((slot_9 * 4096) + add_130);  // #1198 #1199 #1200
                                                const int64_t add_132 = i01 + 1LL;  // #1201
                                                const float p01_1 = atlas_cache.load((slot_9 * 4096) + add_132);  // #1203 #1204 #1205
                                                const int64_t add_134 = i10 + 1LL;  // #1206
                                                const float p10_1 = atlas_cache.load((slot_9 * 4096) + add_134);  // #1208 #1209 #1210
                                                const int64_t add_136 = i11 + 1LL;  // #1211
                                                const float p11_1 = atlas_cache.load((slot_9 * 4096) + add_136);  // #1213 #1214 #1215
                                                const float green_1 = (((p00_1 * (1.0f - ax)) + (p01_1 * ax)) * (1.0f - ay)) + (((p10_1 * (1.0f - ax)) + (p11_1 * ax)) * ay);  // #1216 #1217 #1218 #1219 #1220 #1221 #1222 #1223 #1224 #1225 #1226 #1227
                                                const int64_t add_140 = i00 + 2LL;  // #1228
                                                const float p00_2 = atlas_cache.load((slot_9 * 4096) + add_140);  // #1230 #1231 #1232
                                                const int64_t add_142 = i01 + 2LL;  // #1233
                                                const float p01_2 = atlas_cache.load((slot_9 * 4096) + add_142);  // #1235 #1236 #1237
                                                const int64_t add_144 = i10 + 2LL;  // #1238
                                                const float p10_2 = atlas_cache.load((slot_9 * 4096) + add_144);  // #1240 #1241 #1242
                                                const int64_t add_146 = i11 + 2LL;  // #1243
                                                const float p11_2 = atlas_cache.load((slot_9 * 4096) + add_146);  // #1245 #1246 #1247
                                                blue_2_state = (((p00_2 * (1.0f - ax)) + (p01_2 * ax)) * (1.0f - ay)) + (((p10_2 * (1.0f - ax)) + (p11_2 * ax)) * ay);  // #1248 #1249 #1250 #1251 #1252 #1253 #1254 #1255 #1256 #1257 #1258 #1259 #2263
                                                green_2_state = green_1;  // #2264
                                                invalid_1_state = 0;  // #2265
                                                red_2_state = red_1;  // #2266
                                            } else {
                                                blue_2_state = blue;  // #2267
                                                green_2_state = green;  // #2268
                                                invalid_1_state = 1;  // #2269
                                                red_2_state = red;  // #2270
                                            }
                                            const float blue_2 = (float)(blue_2_state);  // #2271
                                            const float green_2 = (float)(green_2_state);  // #2272
                                            const int32_t invalid_1 = (int32_t)(invalid_1_state);  // #2273
                                            const float red_2 = (float)(red_2_state);  // #2274
                                            blue_3_state = blue_2;  // #2275
                                            green_3_state = green_2;  // #2276
                                            invalid_2_state = invalid_1;  // #2277
                                            red_3_state = red_2;  // #2278
                                        } else {
                                            blue_3_state = blue;  // #2279
                                            green_3_state = green;  // #2280
                                            invalid_2_state = 1;  // #2281
                                            red_3_state = red;  // #2282
                                        }
                                        const float blue_3 = (float)(blue_3_state);  // #2283
                                        const float green_3 = (float)(green_3_state);  // #2284
                                        const int32_t invalid_2 = (int32_t)(invalid_2_state);  // #2285
                                        const float red_3 = (float)(red_3_state);  // #2286
                                        blue_8_state = blue_3;  // #2287
                                        green_8_state = green_3;  // #2288
                                        invalid_5_state = invalid_2;  // #2289
                                        red_8_state = red_3;  // #2290
                                    } else {
                                        const float red_4 = (float)(0.0f);  // #1266
                                        const float green_4 = (float)(0.0f);  // #1267
                                        const float blue_4 = (float)(0.0f);  // #1268
                                        const bool cmp_63 = u >= 0.0f;  // #1269
                                        bool choice_30_state = false;  // #2291
                                        if (cmp_63) {  // #1310
                                            const bool cmp_64 = u <= 1.0f;  // #1270
                                            bool choice_29_state = false;  // #2292
                                            if (cmp_64) {  // #1307
                                                const bool cmp_65 = v_2 >= 0.0f;  // #1271
                                                bool choice_28_state = false;  // #2293
                                                if (cmp_65) {  // #1304
                                                    const bool cmp_66 = v_2 <= 1.0f;  // #1272
                                                    bool choice_27_state = false;  // #2294
                                                    if (cmp_66) {  // #1301
                                                        const bool cmp_67 = width_2 > 0LL;  // #1273
                                                        bool choice_26_state = false;  // #2295
                                                        if (cmp_67) {  // #1298
                                                            const bool cmp_68 = height_1 > 0LL;  // #1274
                                                            bool choice_25_state = false;  // #2296
                                                            if (cmp_68) {  // #1295
                                                                const bool cmp_69 = width_2 < 2147483648LL;  // #1275
                                                                bool choice_24_state = false;  // #2297
                                                                if (cmp_69) {  // #1292
                                                                    const bool cmp_70 = height_1 < 2147483648LL;  // #1276
                                                                    bool choice_23_state = false;  // #2298
                                                                    if (cmp_70) {  // #1289
                                                                        const bool cmp_71 = (width_2 * height_1) < 2147483648LL;  // #1277 #1278
                                                                        bool choice_22_state = false;  // #2299
                                                                        if (cmp_71) {  // #1286
                                                                            const bool cmp_72 = offset_4 >= 0LL;  // #1279
                                                                            bool choice_21_state = false;  // #2300
                                                                            if (cmp_72) {  // #1283
                                                                                choice_21_state = offset_4 < texels;  // #1280 #2301
                                                                            } else {
                                                                                choice_21_state = false;  // #2302
                                                                            }
                                                                            choice_22_state = (bool)(choice_21_state);  // #2303 #2304
                                                                        } else {
                                                                            choice_22_state = false;  // #2305
                                                                        }
                                                                        choice_23_state = (bool)(choice_22_state);  // #2306 #2307
                                                                    } else {
                                                                        choice_23_state = false;  // #2308
                                                                    }
                                                                    choice_24_state = (bool)(choice_23_state);  // #2309 #2310
                                                                } else {
                                                                    choice_24_state = false;  // #2311
                                                                }
                                                                choice_25_state = (bool)(choice_24_state);  // #2312 #2313
                                                            } else {
                                                                choice_25_state = false;  // #2314
                                                            }
                                                            choice_26_state = (bool)(choice_25_state);  // #2315 #2316
                                                        } else {
                                                            choice_26_state = false;  // #2317
                                                        }
                                                        choice_27_state = (bool)(choice_26_state);  // #2318 #2319
                                                    } else {
                                                        choice_27_state = false;  // #2320
                                                    }
                                                    choice_28_state = (bool)(choice_27_state);  // #2321 #2322
                                                } else {
                                                    choice_28_state = false;  // #2323
                                                }
                                                choice_29_state = (bool)(choice_28_state);  // #2324 #2325
                                            } else {
                                                choice_29_state = false;  // #2326
                                            }
                                            choice_30_state = (bool)(choice_29_state);  // #2327 #2328
                                        } else {
                                            choice_30_state = false;  // #2329
                                        }
                                        const bool choice_30 = (bool)(choice_30_state);  // #2330
                                        float blue_7_state = 0.0f;  // #2331
                                        float green_7_state = 0.0f;  // #2332
                                        int32_t invalid_4_state = 0;  // #2333
                                        float red_7_state = 0.0f;  // #2334
                                        if (choice_30) {  // #1488
                                            const float x_8 = (u * (float)(width_2)) - 0.5f;  // #1311 #1312 #1313
                                            const float y_8 = (v_2 * (float)(height_1)) - 0.5f;  // #1314 #1315 #1316
                                            const int64_t truncated_4 = (int64_t)(x_8);  // #1317
                                            const bool cmp_74 = (float)(truncated_4) > x_8;  // #1318 #1319
                                            int64_t x0_1_state = 0LL;  // #2335
                                            if (cmp_74) {  // #1323
                                                x0_1_state = truncated_4 - 1LL;  // #1320 #2336
                                            } else {
                                                x0_1_state = truncated_4;  // #2337
                                            }
                                            const int64_t x0_1 = (int64_t)(x0_1_state);  // #2338
                                            const int64_t truncated_6 = (int64_t)(y_8);  // #1324
                                            const bool cmp_75 = (float)(truncated_6) > y_8;  // #1325 #1326
                                            int64_t y0_1_state = 0LL;  // #2339
                                            if (cmp_75) {  // #1330
                                                y0_1_state = truncated_6 - 1LL;  // #1327 #2340
                                            } else {
                                                y0_1_state = truncated_6;  // #2341
                                            }
                                            const int64_t y0_1 = (int64_t)(y0_1_state);  // #2342
                                            const float ax_1 = x_8 - (float)(x0_1);  // #1331 #1332
                                            const float ay_1 = y_8 - (float)(y0_1);  // #1333 #1334
                                            const bool cmp_76 = x0_1 < 0LL;  // #1338
                                            int64_t xa_1_state = 0LL;  // #2343
                                            if (cmp_76) {  // #1347
                                                xa_1_state = x0_1 + width_2;  // #1339 #2344
                                            } else {
                                                const bool cmp_77 = x0_1 >= width_2;  // #1340
                                                int64_t result_19_state = 0LL;  // #2345
                                                if (cmp_77) {  // #1344
                                                    result_19_state = x0_1 - width_2;  // #1341 #2346
                                                } else {
                                                    result_19_state = x0_1;  // #2347
                                                }
                                                xa_1_state = (int64_t)(result_19_state);  // #2348 #2349
                                            }
                                            const int64_t xa_1 = (int64_t)(xa_1_state);  // #2350
                                            const int64_t add_150 = x0_1 + 1LL;  // #1348
                                            const bool cmp_78 = add_150 < 0LL;  // #1352
                                            int64_t xb_1_state = 0LL;  // #2351
                                            if (cmp_78) {  // #1361
                                                xb_1_state = add_150 + width_2;  // #1353 #2352
                                            } else {
                                                const bool cmp_79 = add_150 >= width_2;  // #1354
                                                int64_t result_23_state = 0LL;  // #2353
                                                if (cmp_79) {  // #1358
                                                    result_23_state = add_150 - width_2;  // #1355 #2354
                                                } else {
                                                    result_23_state = add_150;  // #2355
                                                }
                                                xb_1_state = (int64_t)(result_23_state);  // #2356 #2357
                                            }
                                            const int64_t xb_1 = (int64_t)(xb_1_state);  // #2358
                                            const bool cmp_80 = y0_1 < 0LL;  // #1365
                                            int64_t ya_1_state = 0LL;  // #2359
                                            if (cmp_80) {  // #1374
                                                ya_1_state = y0_1 + height_1;  // #1366 #2360
                                            } else {
                                                const bool cmp_81 = y0_1 >= height_1;  // #1367
                                                int64_t result_27_state = 0LL;  // #2361
                                                if (cmp_81) {  // #1371
                                                    result_27_state = y0_1 - height_1;  // #1368 #2362
                                                } else {
                                                    result_27_state = y0_1;  // #2363
                                                }
                                                ya_1_state = (int64_t)(result_27_state);  // #2364 #2365
                                            }
                                            const int64_t ya_1 = (int64_t)(ya_1_state);  // #2366
                                            const int64_t add_151 = y0_1 + 1LL;  // #1375
                                            const bool cmp_82 = add_151 < 0LL;  // #1379
                                            int64_t yb_1_state = 0LL;  // #2367
                                            if (cmp_82) {  // #1388
                                                yb_1_state = add_151 + height_1;  // #1380 #2368
                                            } else {
                                                const bool cmp_83 = add_151 >= height_1;  // #1381
                                                int64_t result_31_state = 0LL;  // #2369
                                                if (cmp_83) {  // #1385
                                                    result_31_state = add_151 - height_1;  // #1382 #2370
                                                } else {
                                                    result_31_state = add_151;  // #2371
                                                }
                                                yb_1_state = (int64_t)(result_31_state);  // #2372 #2373
                                            }
                                            const int64_t yb_1 = (int64_t)(yb_1_state);  // #2374
                                            const int64_t last_7 = (offset_4 + (Max(ya_1, yb_1) * width_2)) + Max(xa_1, xb_1);  // #1389 #1390 #1391 #1392 #1393
                                            const bool cmp_84 = last_7 < texels;  // #1394
                                            float blue_6_state = 0.0f;  // #2375
                                            float green_6_state = 0.0f;  // #2376
                                            int32_t invalid_3_state = 0;  // #2377
                                            float red_6_state = 0.0f;  // #2378
                                            if (cmp_84) {  // #1485
                                                const int64_t add_153 = offset_4 + (ya_1 * width_2);  // #1395 #1396
                                                const int64_t i00_1 = 3LL * (add_153 + xa_1);  // #1397 #1398
                                                const int64_t i01_1 = 3LL * (add_153 + xb_1);  // #1401 #1402
                                                const int64_t add_157 = offset_4 + (yb_1 * width_2);  // #1403 #1404
                                                const int64_t i10_1 = 3LL * (add_157 + xa_1);  // #1405 #1406
                                                const int64_t i11_1 = 3LL * (add_157 + xb_1);  // #1409 #1410
                                                const float p00_3 = atlas.load(i00_1);  // #1413
                                                const float p01_3 = atlas.load(i01_1);  // #1416
                                                const float p10_3 = atlas.load(i10_1);  // #1419
                                                const float p11_3 = atlas.load(i11_1);  // #1422
                                                const float red_5 = (((p00_3 * (1.0f - ax_1)) + (p01_3 * ax_1)) * (1.0f - ay_1)) + (((p10_3 * (1.0f - ax_1)) + (p11_3 * ax_1)) * ay_1);  // #1423 #1424 #1425 #1426 #1427 #1428 #1429 #1430 #1431 #1432 #1433 #1434
                                                const float p00_4 = atlas.load(i00_1 + 1LL);  // #1435 #1437
                                                const float p01_4 = atlas.load(i01_1 + 1LL);  // #1438 #1440
                                                const float p10_4 = atlas.load(i10_1 + 1LL);  // #1441 #1443
                                                const float p11_4 = atlas.load(i11_1 + 1LL);  // #1444 #1446
                                                const float green_5 = (((p00_4 * (1.0f - ax_1)) + (p01_4 * ax_1)) * (1.0f - ay_1)) + (((p10_4 * (1.0f - ax_1)) + (p11_4 * ax_1)) * ay_1);  // #1447 #1448 #1449 #1450 #1451 #1452 #1453 #1454 #1455 #1456 #1457 #1458
                                                const float p00_5 = atlas.load(i00_1 + 2LL);  // #1459 #1461
                                                const float p01_5 = atlas.load(i01_1 + 2LL);  // #1462 #1464
                                                const float p10_5 = atlas.load(i10_1 + 2LL);  // #1465 #1467
                                                const float p11_5 = atlas.load(i11_1 + 2LL);  // #1468 #1470
                                                blue_6_state = (((p00_5 * (1.0f - ax_1)) + (p01_5 * ax_1)) * (1.0f - ay_1)) + (((p10_5 * (1.0f - ax_1)) + (p11_5 * ax_1)) * ay_1);  // #1471 #1472 #1473 #1474 #1475 #1476 #1477 #1478 #1479 #1480 #1481 #1482 #2379
                                                green_6_state = green_5;  // #2380
                                                invalid_3_state = 0;  // #2381
                                                red_6_state = red_5;  // #2382
                                            } else {
                                                blue_6_state = blue_4;  // #2383
                                                green_6_state = green_4;  // #2384
                                                invalid_3_state = 1;  // #2385
                                                red_6_state = red_4;  // #2386
                                            }
                                            const float blue_6 = (float)(blue_6_state);  // #2387
                                            const float green_6 = (float)(green_6_state);  // #2388
                                            const int32_t invalid_3 = (int32_t)(invalid_3_state);  // #2389
                                            const float red_6 = (float)(red_6_state);  // #2390
                                            blue_7_state = blue_6;  // #2391
                                            green_7_state = green_6;  // #2392
                                            invalid_4_state = invalid_3;  // #2393
                                            red_7_state = red_6;  // #2394
                                        } else {
                                            blue_7_state = blue_4;  // #2395
                                            green_7_state = green_4;  // #2396
                                            invalid_4_state = 1;  // #2397
                                            red_7_state = red_4;  // #2398
                                        }
                                        const float blue_7 = (float)(blue_7_state);  // #2399
                                        const float green_7 = (float)(green_7_state);  // #2400
                                        const int32_t invalid_4 = (int32_t)(invalid_4_state);  // #2401
                                        const float red_7 = (float)(red_7_state);  // #2402
                                        blue_8_state = blue_7;  // #2403
                                        green_8_state = green_7;  // #2404
                                        invalid_5_state = invalid_4;  // #2405
                                        red_8_state = red_7;  // #2406
                                    }
                                    const float blue_8 = (float)(blue_8_state);  // #2407
                                    const float green_8 = (float)(green_8_state);  // #2408
                                    const int32_t invalid_5 = (int32_t)(invalid_5_state);  // #2409
                                    const float red_8 = (float)(red_8_state);  // #2410
                                    const int32_t invalid_6 = invalid_carry | invalid_5;  // #1492
                                    blue_9_state = blue_8;  // #2411
                                    green_9_state = green_8;  // #2412
                                    height_2_state = height_1;  // #2413
                                    invalid_7_state = invalid_6;  // #2414
                                    mip_2_state = mip_1;  // #2415
                                    offset_5_state = offset_4;  // #2416
                                    red_9_state = red_8;  // #2417
                                    width_3_state = width_2;  // #2418
                                } else {
                                    blue_9_state = cast_19;  // #2419
                                    green_9_state = cast_18;  // #2420
                                    height_2_state = height_carry;  // #2421
                                    invalid_7_state = 1;  // #2422
                                    mip_2_state = mip_carry;  // #2423
                                    offset_5_state = offset_carry;  // #2424
                                    red_9_state = cast_17;  // #2425
                                    width_3_state = width_carry;  // #2426
                                }
                                const float blue_9 = (float)(blue_9_state);  // #2427
                                const float green_9 = (float)(green_9_state);  // #2428
                                const int64_t height_2 = (int64_t)(height_2_state);  // #2429
                                const int32_t invalid_7 = (int32_t)(invalid_7_state);  // #2430
                                const int64_t mip_2 = (int64_t)(mip_2_state);  // #2431
                                const int64_t offset_5 = (int64_t)(offset_5_state);  // #2432
                                const float red_9 = (float)(red_9_state);  // #2433
                                const int64_t width_3 = (int64_t)(width_3_state);  // #2434
                                blue_10_state = blue_9;  // #2435
                                green_10_state = green_9;  // #2436
                                height_3_state = height_2;  // #2437
                                invalid_8_state = invalid_7;  // #2438
                                mip_3_state = mip_2;  // #2439
                                offset_6_state = offset_5;  // #2440
                                red_10_state = red_9;  // #2441
                                width_4_state = width_3;  // #2442
                            } else {
                                blue_10_state = cast_19;  // #2443
                                green_10_state = cast_18;  // #2444
                                height_3_state = height_carry;  // #2445
                                invalid_8_state = invalid_carry;  // #2446
                                mip_3_state = mip_carry;  // #2447
                                offset_6_state = offset_carry;  // #2448
                                red_10_state = cast_17;  // #2449
                                width_4_state = width_carry;  // #2450
                            }
                            const float blue_10 = (float)(blue_10_state);  // #2451
                            const float green_10 = (float)(green_10_state);  // #2452
                            const int64_t height_3 = (int64_t)(height_3_state);  // #2453
                            const int32_t invalid_8 = (int32_t)(invalid_8_state);  // #2454
                            const int64_t mip_3 = (int64_t)(mip_3_state);  // #2455
                            const int64_t offset_6 = (int64_t)(offset_6_state);  // #2456
                            const float red_10 = (float)(red_10_state);  // #2457
                            const int64_t width_4 = (int64_t)(width_4_state);  // #2458
                            colors.store(lane_3, (float)(red_10 * base_r_1));  // #1499 #1501
                            colors.store(64 + lane_3, (float)(green_10 * base_g_1));  // #1504 #1502 #1505
                            colors.store(128 + lane_3, (float)(blue_10 * base_b_1));  // #1508 #1506 #1509
                            base_b_2_state = base_b_1;  // #2459
                            base_g_2_state = base_g_1;  // #2460
                            base_r_2_state = base_r_1;  // #2461
                            count_4_state = count_2;  // #2462
                            height_4_state = height_3;  // #2463
                            invalid_9_state = invalid_8;  // #2464
                            last_8_state = last_5;  // #2465
                            mip_4_state = mip_3;  // #2466
                            offset_7_state = offset_6;  // #2467
                            slot_10_state = slot_8;  // #2468
                            width_5_state = width_4;  // #2469
                        } else {
                            base_b_2_state = base_b_carry;  // #2470
                            base_g_2_state = base_g_carry;  // #2471
                            base_r_2_state = base_r_carry;  // #2472
                            count_4_state = count_carry;  // #2473
                            height_4_state = height_carry;  // #2474
                            invalid_9_state = invalid_carry;  // #2475
                            last_8_state = last_carry_1;  // #2476
                            mip_4_state = mip_carry;  // #2477
                            offset_7_state = offset_carry;  // #2478
                            slot_10_state = slot_carry_1;  // #2479
                            width_5_state = width_carry;  // #2480
                        }
                        const float base_b_2 = (float)(base_b_2_state);  // #2481
                        const float base_g_2 = (float)(base_g_2_state);  // #2482
                        const float base_r_2 = (float)(base_r_2_state);  // #2483
                        const int64_t count_4 = (int64_t)(count_4_state);  // #2484
                        const int64_t height_4 = (int64_t)(height_4_state);  // #2485
                        const int32_t invalid_9 = (int32_t)(invalid_9_state);  // #2486
                        const int32_t last_8 = (int32_t)(last_8_state);  // #2487
                        const int64_t mip_4 = (int64_t)(mip_4_state);  // #2488
                        const int64_t offset_7 = (int64_t)(offset_7_state);  // #2489
                        const int32_t slot_10 = (int32_t)(slot_10_state);  // #2490
                        const int64_t width_5 = (int64_t)(width_5_state);  // #2491
                        base_b_3_state = base_b_2;  // #2492
                        base_g_3_state = base_g_2;  // #2493
                        base_r_3_state = base_r_2;  // #2494
                        count_5_state = count_4;  // #2495
                        height_5_state = height_4;  // #2496
                        invalid_10_state = invalid_9;  // #2497
                        last_9_state = last_8;  // #2498
                        mip_5_state = mip_4;  // #2499
                        offset_8_state = offset_7;  // #2500
                        slot_11_state = slot_10;  // #2501
                        width_6_state = width_5;  // #2502
                    }
                    const int32_t invalid_10 = (int32_t)(invalid_10_state);  // #2504
                    const int32_t sample_error = sample_error_carry | invalid_10;  // #1515
                    PipeBarrier<PIPE_ALL>();  // #1516
                    const int32_t mod_5 = sample & 1;  // #1517
                    const int32_t div_8 = sample / 2;  // #1518
                    SetMaskCount();  // #1519
                    SetVectorMask(192);  // #1519
                    vmaxs(colors.ptr(), colors.ptr(), (float)(1e-30f), (uint8_t)(3), (uint16_t)1, (uint16_t)1, (uint8_t)8, (uint8_t)8, false, false);  // #1519
                    SetMaskNorm();  // #1519
                    ResetMask();  // #1519
                    PipeBarrier<PIPE_V>();  // #1520
                    SetMaskCount();  // #1521
                    SetVectorMask(192);  // #1521
                    vmins(colors.ptr(), colors.ptr(), (float)(1.0f), (uint8_t)(3), (uint16_t)1, (uint16_t)1, (uint8_t)8, (uint8_t)8, false, false);  // #1521
                    SetMaskNorm();  // #1521
                    ResetMask();  // #1521
                    PipeBarrier<PIPE_V>();  // #1522
                    SetMaskCount();  // #1523
                    SetVectorMask(192);  // #1523
                    vln(colors.ptr(), colors.ptr(), (uint8_t)(3), (uint16_t)1, (uint16_t)1, (uint8_t)8, (uint8_t)8);  // #1523
                    SetMaskNorm();  // #1523
                    ResetMask();  // #1523
                    PipeBarrier<PIPE_V>();  // #1524
                    SetMaskCount();  // #1525
                    SetVectorMask(192);  // #1525
                    vmuls(colors.ptr(), colors.ptr(), (float)(load_3), (uint8_t)(3), (uint16_t)1, (uint16_t)1, (uint16_t)8, (uint16_t)8);  // #1525
                    SetMaskNorm();  // #1525
                    ResetMask();  // #1525
                    PipeBarrier<PIPE_V>();  // #1526
                    SetMaskCount();  // #1527
                    SetVectorMask(192);  // #1527
                    vexp(colors.ptr(), colors.ptr(), (uint8_t)(3), (uint16_t)1, (uint16_t)1, (uint8_t)8, (uint8_t)8);  // #1527
                    SetMaskNorm();  // #1527
                    ResetMask();  // #1527
                    PipeBarrier<PIPE_V>();  // #1528
                    SetMaskCount();  // #1529
                    SetVectorMask(192);  // #1529
                    vmuls(colors.ptr(), colors.ptr(), (float)(255.0f), (uint8_t)(3), (uint16_t)1, (uint16_t)1, (uint16_t)8, (uint16_t)8);  // #1529
                    SetMaskNorm();  // #1529
                    ResetMask();  // #1529
                    PipeBarrier<PIPE_V>();  // #1530
                    vmul(colors.ptr(), colors.ptr(), factors.ptr(), (uint8_t)(3), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)8, (uint8_t)8, (uint8_t)0);  // #1531
                    PipeBarrier<PIPE_V>();  // #1532
                    SetMaskCount();  // #1533
                    SetVectorMask(192);  // #1533
                    vmins(colors.ptr(), colors.ptr(), (float)(255.0f), (uint8_t)(3), (uint16_t)1, (uint16_t)1, (uint8_t)8, (uint8_t)8, false, false);  // #1533
                    SetMaskNorm();  // #1533
                    ResetMask();  // #1533
                    PipeBarrier<PIPE_ALL>();  // #1534
                    if (background_2) {  // #1557
                        for (int32_t lane_4 = 0; lane_4 < valid; lane_4 += 1) {  // #2505
                            const int32_t add_181 = (2 * lane_4) + mod_5;  // #1535 #1536
                            if (ids.load((div_8 * 128) + add_181) == 2147483647) {  // #1538 #1539 #1540 #1541 #1553
                                colors.store(lane_4, (float)(185.0f));  // #1543 #1544
                                colors.store(64 + lane_4, (float)(185.0f));  // #1546 #1547 #1548
                                colors.store(128 + lane_4, (float)(185.0f));  // #1550 #1551 #1552
                            }
                        }
                        PipeBarrier<PIPE_ALL>();  // #1556
                    }
                    SetMaskCount();  // #1558
                    SetVectorMask(192);  // #1558
                    vadd(pooled.ptr(), pooled.ptr(), colors.ptr(), (uint8_t)(3), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)8, (uint8_t)8, (uint8_t)8);  // #1558
                    SetMaskNorm();  // #1558
                    ResetMask();  // #1558
                    PipeBarrier<PIPE_V>();  // #1559
                    sample_error_1_state = sample_error;  // #2506
                    shade_error_1_state = shade_error;  // #2507
                }
                const int32_t sample_error_1 = (int32_t)(sample_error_1_state);  // #2509
                const int32_t shade_error_1 = (int32_t)(shade_error_1_state);  // #2510
                PipeBarrier<PIPE_V>();  // c220: V-V hazard #1562
                SetMaskCount();  // #1562
                SetVectorMask(192);  // #1562
                vmuls(pooled.ptr(), pooled.ptr(), (float)(0.25f), (uint8_t)(3), (uint16_t)1, (uint16_t)1, (uint16_t)8, (uint16_t)8);  // #1562
                SetMaskNorm();  // #1562
                ResetMask();  // #1562
                PipeBarrier<PIPE_V>();  // #1563
                const Tensor<float, Position::UB> view_85 = pooled;  // #1564
                ResetMask();  // #1565
                vgather((__ubuf__ uint32_t*)(pixels.ptr()), interleave.ptr(), (uint32_t)((uint64_t)(view_85.ptr()) + (uint64_t)(0)), (uint16_t)8, (uint8_t)(3));  // #1565
                PipeBarrier<PIPE_V>();  // #1566
                SetMaskCount();  // #1567
                SetVectorMask(192);  // #1567
                vadds(pixels.ptr(), pixels.ptr(), (float)(0.5f), (uint8_t)(3), (uint16_t)1, (uint16_t)1, (uint16_t)8, (uint16_t)8);  // #1567
                SetMaskNorm();  // #1567
                ResetMask();  // #1567
                PipeBarrier<PIPE_V>();  // #1568
                SetMaskCount();  // #1569
                SetVectorMask(192);  // #1569
                vconv_f322s16z(integers.ptr(), pixels.ptr(), (uint8_t)(3), (uint16_t)1, (uint16_t)1, (uint16_t)4, (uint16_t)8);  // #1569
                SetMaskNorm();  // #1569
                ResetMask();  // #1569
                PipeBarrier<PIPE_V>();  // #1570
                SetMaskCount();  // #1571
                SetVectorMask(192);  // #1571
                vconv_s162f16(half_.ptr(), integers.ptr(), (uint8_t)(2), (uint16_t)1, (uint16_t)1, (uint16_t)8, (uint16_t)8);  // #1571
                SetMaskNorm();  // #1571
                ResetMask();  // #1571
                PipeBarrier<PIPE_V>();  // #1572
                SetMaskCount();  // #1573
                SetVectorMask(192);  // #1573
                vconv_f162u8z(packed.ptr(), half_.ptr(), (uint8_t)(2), (uint16_t)1, (uint16_t)1, (uint16_t)4, (uint16_t)8);  // #1573
                SetMaskNorm();  // #1573
                ResetMask();  // #1573
                PipeBarrier<PIPE_ALL>();  // #1574
                const int32_t mul_196 = 3 * first;  // #1575
                const GMTensor<uint8_t> view_86 = rgb[((view_1 * rgb_pitch) + mul_196)];  // #1579 #1576 #1577 #1578
                ub_to_gm_pad(view_86, packed, 1, 3 * valid, 0, 0);  // #1580 #1581
                sample_error_2_state = sample_error_1;  // #2511
                shade_error_2_state = shade_error_1;  // #2512
            }
            const int32_t sample_error_2 = (int32_t)(sample_error_2_state);  // #2513
            const int32_t shade_error_2 = (int32_t)(shade_error_2_state);  // #2514
            shade_flags.store(0, (int32_t)(shade_error_2));  // #1586
            sample_flags.store(0, (int32_t)(sample_error_2));  // #1588
            PipeBarrier<PIPE_ALL>();  // #1589
            const GMTensor<int32_t> view_87 = shade_status[((view_1 * (blocks * 8)) + (group * 8))];  // #1592
            ub_to_gm_pad(view_87, shade_flags, 1, 32, 0, 0);  // #1593
            const GMTensor<int32_t> view_88 = sample_status[((view_1 * (blocks * 8)) + (group * 8))];  // #1596
            ub_to_gm_pad(view_88, sample_flags, 1, 32, 0, 0);  // #1597
            PipeBarrier<PIPE_ALL>();  // #1598
        }
    }
    return;  // #1603
}
