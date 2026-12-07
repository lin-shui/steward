#pragma once
#include "tensorutils_cce.h"
using namespace ascrip;

__aicore__ inline void robocasa_batch_prepare_shading_vec(GM_ADDR triangles_, GM_ADDR vertices_, GM_ADDR faces_, GM_ADDR rgba_, GM_ADDR mode_, GM_ADDR textures_, GM_ADDR uv_, GM_ADDR directions_, GM_ADDR slots_, GM_ADDR rays_, GM_ADDR light_, GM_ADDR sf_, GM_ADDR si_, GM_ADDR status_, int32_t pixels, int32_t vertex_count, int32_t face_count, int32_t attribute_count, int32_t texture_count, int32_t ray_count, int32_t pitch, int32_t blocks, int32_t width, int32_t triangle_count, int32_t triangle_base, int32_t face_base, int32_t attribute_base, int32_t pixel_pitch, int32_t vertex_pitch, int32_t views, GM_ADDR workspace)
{
    GMTensor<int32_t> triangles((__gm__ int32_t*)triangles_);
    GMTensor<float> vertices((__gm__ float*)vertices_);
    GMTensor<int64_t> faces((__gm__ int64_t*)faces_);
    GMTensor<float> rgba((__gm__ float*)rgba_);
    GMTensor<int32_t> mode((__gm__ int32_t*)mode_);
    GMTensor<int32_t> textures((__gm__ int32_t*)textures_);
    GMTensor<float> uv((__gm__ float*)uv_);
    GMTensor<float> directions((__gm__ float*)directions_);
    GMTensor<int64_t> slots((__gm__ int64_t*)slots_);
    GMTensor<float> rays((__gm__ float*)rays_);
    GMTensor<float> light((__gm__ float*)light_);
    GMTensor<float> sf((__gm__ float*)sf_);
    GMTensor<int64_t> si((__gm__ int64_t*)si_);
    GMTensor<int32_t> status((__gm__ int32_t*)status_);
    SetAtomicNone();
    ResetMask();
    SetMaskNorm();
    const int32_t core = GetVecIdx();  // #1
    const int32_t view = ascrip::FloorMod<int32_t>(core, views);  // #2
    const int32_t idiv_1 = core / views;  // #1536
    const int32_t idiv_2 = core % views;  // #1537
    const int32_t vec_count = GetVecNum();  // #4
    const int32_t sub_1 = ((vec_count + views) - 1) - view;  // #5 #6 #7
    const int32_t idiv_9 = sub_1 / views;  // #1544
    const int32_t idiv_10 = sub_1 % views;  // #1545
    const bool idiv_11 = idiv_10 != 0;  // #1546
    const bool idiv_12 = sub_1 < 0;  // #1547
    const bool idiv_14 = idiv_12 != false;  // #1549
    const bool idiv_15 = idiv_11 && idiv_14;  // #1550
    const int32_t idiv_16 = (idiv_15) ? (1) : (0);  // #1551
    const int32_t workers = idiv_9 - idiv_16;  // #8
    const GMTensor<float> view_4 = sf[(view * (13 * pitch))];  // #13
    const GMTensor<int64_t> view_5 = si[(view * (5 * pitch))];  // #14
    const GMTensor<int32_t> view_6 = status[(view * (blocks * 8))];  // #15
    const Tensor<float, Position::UB> points((uint64_t)(0));  // #16
    const Tensor<float, Position::UB> screen_rays((uint64_t)(2304));  // #17
    const Tensor<float, Position::UB> material((uint64_t)(3328));  // #18
    const Tensor<float, Position::UB> normal((uint64_t)(5632));  // #19
    const Tensor<float, Position::UB> terms((uint64_t)(6400));  // #20
    const Tensor<float, Position::UB> work((uint64_t)(7936));  // #21
    const Tensor<float, Position::UB> delta((uint64_t)(8704));  // #22
    const Tensor<float, Position::UB> values((uint64_t)(9472));  // #23
    const Tensor<float, Position::UB> weights((uint64_t)(10240));  // #24
    const Tensor<float, Position::UB> safe_rays((uint64_t)(11008));  // #25
    const Tensor<float, Position::UB> cube_z((uint64_t)(11776));  // #26
    const Tensor<float, Position::UB> cube_ratios((uint64_t)(12544));  // #27
    const Tensor<int32_t, Position::UB> tex_id((uint64_t)(14848));  // #28
    const Tensor<float, Position::UB> floats((uint64_t)(15104));  // #29
    const Tensor<int64_t, Position::UB> integers((uint64_t)(18432));  // #30
    const Tensor<int32_t, Position::UB> state((uint64_t)(20992));  // #31
    const float load = light.load(4);  // #33
    const float load_1 = light.load(5);  // #35
    const float load_2 = light.load(6);  // #37
    SetMaskCount();  // #38
    SetVectorMask(8);  // #38
    vector_dup(state.ptr(), (int32_t)(0), (uint8_t)(1), (uint16_t)1, 1, (uint8_t)8, 0);  // #38
    SetMaskNorm();  // #38
    ResetMask();  // #38
    PipeBarrier<PIPE_ALL>();  // #39
    for (int32_t group = idiv_1; ((workers) > 0 ? group < blocks : group > blocks); group += workers) {  // #1521
        const int32_t base = group * 64;  // #40
        const int32_t valid = Min(64, pixels - base);  // #41 #42
        PipeBarrier<PIPE_V>();  // c220: V-V hazard #43
        SetMaskCount();  // #43
        SetVectorMask(576);  // #43
        vector_dup(points.ptr(), (float)(0.0f), (uint8_t)(9), (uint16_t)1, 1, (uint8_t)8, 0);  // #43
        SetMaskNorm();  // #43
        ResetMask();  // #43
        SetMaskCount();  // #44
        SetVectorMask(256);  // #44
        vector_dup(screen_rays.ptr(), (float)(0.0f), (uint8_t)(4), (uint16_t)1, 1, (uint8_t)8, 0);  // #44
        SetMaskNorm();  // #44
        ResetMask();  // #44
        SetMaskCount();  // #45
        SetVectorMask(576);  // #45
        vector_dup(material.ptr(), (float)(0.0f), (uint8_t)(9), (uint16_t)1, 1, (uint8_t)8, 0);  // #45
        SetMaskNorm();  // #45
        ResetMask();  // #45
        const Tensor<float, Position::UB> view_7 = floats;  // #46
        SetMaskCount();  // #47
        SetVectorMask(192);  // #47
        vector_dup(view_7.ptr(), (float)(0.0f), (uint8_t)(3), (uint16_t)1, 1, (uint8_t)8, 0);  // #47
        SetMaskNorm();  // #47
        ResetMask();  // #47
        PipeBarrier<PIPE_ALL>();  // #48
        for (int32_t lane = 0; lane < 64; lane += 1) {  // #1294
            integers.store(lane, (int64_t)(0LL));  // #52
            integers.store(lane + 64, (int64_t)(0LL));  // #55 #56
            integers.store(lane + 128, (int64_t)(0LL));  // #59 #60
            integers.store(lane + 192, (int64_t)(0LL));  // #63 #64
            integers.store(lane + 256, (int64_t)(0LL));  // #67 #68
        }
        bool has_cube_5_state = false;  // #1295
        int32_t invalid_index_7_state = 0;  // #1296
        for (int32_t lane_1 = 0; lane_1 < valid; lane_1 += 1) {  // #1341
            const bool has_cube_carry = (bool)(has_cube_5_state);  // #1297
            const int32_t invalid_index_carry = (int32_t)(invalid_index_7_state);  // #1298
            const int32_t pixel = base + lane_1;  // #71
            const int32_t triangle = triangles.load((view * pixel_pitch) + pixel);  // #73 #74 #75
            const bool cmp = triangle != 2147483647;  // #76
            bool has_cube_4_state = false;  // #1299
            int32_t invalid_index_6_state = 0;  // #1300
            if (cmp) {  // #375
                const int32_t rel = triangle - triangle_base;  // #77
                const bool cmp_1 = rel < 0;  // #78
                bool choice_state = false;  // #1301
                if (cmp_1) {  // #82
                    choice_state = true;  // #1302
                } else {
                    choice_state = rel >= triangle_count;  // #79 #1303
                }
                const bool choice = (bool)(choice_state);  // #1304
                bool has_cube_3_state = false;  // #1305
                int32_t invalid_index_5_state = 0;  // #1306
                if (choice) {  // #372
                    const int32_t invalid_index_1 = invalid_index_carry + 1;  // #83
                    has_cube_3_state = has_cube_carry;  // #1307
                    invalid_index_5_state = invalid_index_1;  // #1308
                } else {
                    integers.store(192 + lane_1, (int64_t)(1LL));  // #86 #87
                    const int32_t face = face_base + rel;  // #88
                    const int32_t attr = attribute_base + rel;  // #89
                    const int64_t vertex = faces.load(face * 3);  // #91 #92
                    points.store(lane_1, (float)(vertices.load((view * vertex_pitch) + (vertex * 3LL))));  // #94 #95 #96 #97 #99
                    points.store(64 + lane_1, (float)(vertices.load((view * vertex_pitch) + ((vertex * 3LL) + 1LL))));  // #107 #101 #102 #103 #104 #105 #108
                    points.store(128 + lane_1, (float)(vertices.load((view * vertex_pitch) + ((vertex * 3LL) + 2LL))));  // #116 #110 #111 #112 #113 #114 #117
                    const int64_t vertex_1 = faces.load((face * 3) + 1);  // #119 #120 #121
                    points.store(192 + lane_1, (float)(vertices.load((view * vertex_pitch) + (vertex_1 * 3LL))));  // #128 #123 #124 #125 #126 #129
                    points.store(256 + lane_1, (float)(vertices.load((view * vertex_pitch) + ((vertex_1 * 3LL) + 1LL))));  // #137 #131 #132 #133 #134 #135 #138
                    points.store(320 + lane_1, (float)(vertices.load((view * vertex_pitch) + ((vertex_1 * 3LL) + 2LL))));  // #146 #140 #141 #142 #143 #144 #147
                    const int64_t vertex_2 = faces.load((face * 3) + 2);  // #149 #150 #151
                    points.store(384 + lane_1, (float)(vertices.load((view * vertex_pitch) + (vertex_2 * 3LL))));  // #158 #153 #154 #155 #156 #159
                    points.store(448 + lane_1, (float)(vertices.load((view * vertex_pitch) + ((vertex_2 * 3LL) + 1LL))));  // #167 #161 #162 #163 #164 #165 #168
                    points.store(512 + lane_1, (float)(vertices.load((view * vertex_pitch) + ((vertex_2 * 3LL) + 2LL))));  // #176 #170 #171 #172 #173 #174 #177
                    floats.store(lane_1, (float)(rgba.load(attr * 4)));  // #179 #180 #182
                    floats.store(64 + lane_1, (float)(rgba.load((attr * 4) + 1)));  // #188 #184 #185 #186 #189
                    floats.store(128 + lane_1, (float)(rgba.load((attr * 4) + 2)));  // #195 #191 #192 #193 #196
                    const int32_t mod = ascrip::FloorMod<int32_t>(pixel, width);  // #197
                    const int32_t idiv_17 = pixel / width;  // #1552
                    const int32_t idiv_18 = pixel % width;  // #1553
                    const bool idiv_19 = idiv_18 != 0;  // #1554
                    const bool idiv_20 = pixel < 0;  // #1555
                    const bool idiv_21 = width < 0;  // #1556
                    const bool idiv_22 = idiv_20 != idiv_21;  // #1557
                    const bool idiv_23 = idiv_19 && idiv_22;  // #1558
                    const int32_t idiv_24 = (idiv_23) ? (1) : (0);  // #1559
                    const int32_t div = idiv_17 - idiv_24;  // #198
                    const int32_t add_37 = (div + width) + 1;  // #199 #200
                    screen_rays.store(lane_1, (float)(rays.load((view * ray_count) + mod)));  // #204 #205 #206 #208
                    screen_rays.store(64 + lane_1, (float)(rays.load((view * ray_count) + add_37)));  // #216 #212 #213 #214 #217
                    const int32_t add_45 = mod + 1;  // #218
                    screen_rays.store(128 + lane_1, (float)(rays.load((view * ray_count) + add_45)));  // #225 #221 #222 #223 #226
                    const int32_t add_50 = add_37 + 1;  // #228
                    screen_rays.store(192 + lane_1, (float)(rays.load((view * ray_count) + add_50)));  // #234 #230 #231 #232 #235
                    const int32_t md = mode.load(attr);  // #237
                    const bool cmp_3 = md > 0;  // #238
                    bool has_cube_2_state = false;  // #1309
                    int32_t invalid_index_4_state = 0;  // #1310
                    if (cmp_3) {  // #369
                        const int32_t tx = Max(textures.load(attr), 0);  // #240 #241
                        const bool cmp_4 = tx >= texture_count;  // #242
                        bool has_cube_1_state = false;  // #1311
                        int32_t invalid_index_3_state = 0;  // #1312
                        if (cmp_4) {  // #366
                            const int32_t invalid_index_2 = invalid_index_carry + 1;  // #243
                            has_cube_1_state = has_cube_carry;  // #1313
                            invalid_index_3_state = invalid_index_2;  // #1314
                        } else {
                            integers.store(64 + lane_1, (int64_t)(1LL));  // #246 #247
                            integers.store(lane_1, (int64_t)(slots.load(tx * 6)));  // #249 #250 #252
                            const bool cmp_5 = md == 2;  // #253
                            bool has_cube_state = false;  // #1315
                            if (cmp_5) {  // #363
                                tex_id.store(lane_1, (int32_t)(tx));  // #255
                                integers.store(128 + lane_1, (int64_t)(1LL));  // #258 #259
                                const float value = directions.load(attr * 9);  // #261 #262
                                material.store(lane_1, (float)(value));  // #264
                                const float value_1 = directions.load((attr * 9) + 1);  // #266 #267 #268
                                material.store(192 + lane_1, (float)(value_1));  // #270 #271
                                const float value_2 = directions.load((attr * 9) + 2);  // #273 #274 #275
                                material.store(384 + lane_1, (float)(value_2));  // #277 #278
                                const float value_3 = directions.load((attr * 9) + 3);  // #280 #281 #282
                                material.store(64 + lane_1, (float)(value_3));  // #284 #285
                                const float value_4 = directions.load((attr * 9) + 4);  // #287 #288 #289
                                material.store(256 + lane_1, (float)(value_4));  // #291 #292
                                const float value_5 = directions.load((attr * 9) + 5);  // #294 #295 #296
                                material.store(448 + lane_1, (float)(value_5));  // #298 #299
                                const float value_6 = directions.load((attr * 9) + 6);  // #301 #302 #303
                                material.store(128 + lane_1, (float)(value_6));  // #305 #306
                                const float value_7 = directions.load((attr * 9) + 7);  // #308 #309 #310
                                material.store(320 + lane_1, (float)(value_7));  // #312 #313
                                const float value_8 = directions.load((attr * 9) + 8);  // #315 #316 #317
                                material.store(512 + lane_1, (float)(value_8));  // #319 #320
                                has_cube_state = true;  // #1316
                            } else {
                                const float value_9 = uv.load(attr * 6);  // #322 #323
                                material.store(lane_1, (float)(value_9));  // #325
                                const float value_10 = uv.load((attr * 6) + 1);  // #327 #328 #329
                                material.store(192 + lane_1, (float)(value_10));  // #331 #332
                                const float value_11 = uv.load((attr * 6) + 2);  // #334 #335 #336
                                material.store(64 + lane_1, (float)(value_11));  // #338 #339
                                const float value_12 = uv.load((attr * 6) + 3);  // #341 #342 #343
                                material.store(256 + lane_1, (float)(value_12));  // #345 #346
                                const float value_13 = uv.load((attr * 6) + 4);  // #348 #349 #350
                                material.store(128 + lane_1, (float)(value_13));  // #352 #353
                                const float value_14 = uv.load((attr * 6) + 5);  // #355 #356 #357
                                material.store(320 + lane_1, (float)(value_14));  // #359 #360
                                has_cube_state = has_cube_carry;  // #1317
                            }
                            has_cube_1_state = (bool)(has_cube_state);  // #1318 #1319
                            invalid_index_3_state = invalid_index_carry;  // #1320
                        }
                        const bool has_cube_1 = (bool)(has_cube_1_state);  // #1321
                        const int32_t invalid_index_3 = (int32_t)(invalid_index_3_state);  // #1322
                        has_cube_2_state = has_cube_1;  // #1323
                        invalid_index_4_state = invalid_index_3;  // #1324
                    } else {
                        has_cube_2_state = has_cube_carry;  // #1325
                        invalid_index_4_state = invalid_index_carry;  // #1326
                    }
                    const bool has_cube_2 = (bool)(has_cube_2_state);  // #1327
                    const int32_t invalid_index_4 = (int32_t)(invalid_index_4_state);  // #1328
                    has_cube_3_state = has_cube_2;  // #1329
                    invalid_index_5_state = invalid_index_4;  // #1330
                }
                const bool has_cube_3 = (bool)(has_cube_3_state);  // #1331
                const int32_t invalid_index_5 = (int32_t)(invalid_index_5_state);  // #1332
                has_cube_4_state = has_cube_3;  // #1333
                invalid_index_6_state = invalid_index_5;  // #1334
            } else {
                has_cube_4_state = has_cube_carry;  // #1335
                invalid_index_6_state = invalid_index_carry;  // #1336
            }
            const bool has_cube_4 = (bool)(has_cube_4_state);  // #1337
            const int32_t invalid_index_6 = (int32_t)(invalid_index_6_state);  // #1338
            has_cube_5_state = has_cube_4;  // #1339
            invalid_index_7_state = invalid_index_6;  // #1340
        }
        const bool has_cube_5 = (bool)(has_cube_5_state);  // #1342
        const int32_t invalid_index_7 = (int32_t)(invalid_index_7_state);  // #1343
        PipeBarrier<PIPE_ALL>();  // #378
        const Tensor<float, Position::UB> view_8 = points;  // #379
        const Tensor<float, Position::UB> view_9 = points[192];  // #380
        const Tensor<float, Position::UB> view_10 = points[384];  // #381
        const Tensor<float, Position::UB> view_11 = points[192];  // #382
        const Tensor<float, Position::UB> view_12 = points[192];  // #383
        const Tensor<float, Position::UB> view_13 = points;  // #384
        SetMaskCount();  // #385
        SetVectorMask(64);  // #385
        vsub(view_11.ptr(), view_12.ptr(), view_13.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #385
        SetMaskNorm();  // #385
        ResetMask();  // #385
        const Tensor<float, Position::UB> view_14 = points[384];  // #386
        const Tensor<float, Position::UB> view_15 = points[384];  // #387
        const Tensor<float, Position::UB> view_16 = points;  // #388
        PipeBarrier<PIPE_V>();  // c220: V-V hazard #389
        SetMaskCount();  // #389
        SetVectorMask(64);  // #389
        vsub(view_14.ptr(), view_15.ptr(), view_16.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #389
        SetMaskNorm();  // #389
        ResetMask();  // #389
        const Tensor<float, Position::UB> view_17 = points[256];  // #390
        const Tensor<float, Position::UB> view_18 = points[256];  // #391
        const Tensor<float, Position::UB> view_19 = points[64];  // #392
        PipeBarrier<PIPE_V>();  // c220: V-V hazard #393
        SetMaskCount();  // #393
        SetVectorMask(64);  // #393
        vsub(view_17.ptr(), view_18.ptr(), view_19.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #393
        SetMaskNorm();  // #393
        ResetMask();  // #393
        const Tensor<float, Position::UB> view_20 = points[448];  // #394
        const Tensor<float, Position::UB> view_21 = points[448];  // #395
        const Tensor<float, Position::UB> view_22 = points[64];  // #396
        PipeBarrier<PIPE_V>();  // c220: V-V hazard #397
        SetMaskCount();  // #397
        SetVectorMask(64);  // #397
        vsub(view_20.ptr(), view_21.ptr(), view_22.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #397
        SetMaskNorm();  // #397
        ResetMask();  // #397
        const Tensor<float, Position::UB> view_23 = points[320];  // #398
        const Tensor<float, Position::UB> view_24 = points[320];  // #399
        const Tensor<float, Position::UB> view_25 = points[128];  // #400
        PipeBarrier<PIPE_V>();  // c220: V-V hazard #401
        SetMaskCount();  // #401
        SetVectorMask(64);  // #401
        vsub(view_23.ptr(), view_24.ptr(), view_25.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #401
        SetMaskNorm();  // #401
        ResetMask();  // #401
        const Tensor<float, Position::UB> view_26 = points[512];  // #402
        const Tensor<float, Position::UB> view_27 = points[512];  // #403
        const Tensor<float, Position::UB> view_28 = points[128];  // #404
        PipeBarrier<PIPE_V>();  // c220: V-V hazard #405
        SetMaskCount();  // #405
        SetVectorMask(64);  // #405
        vsub(view_26.ptr(), view_27.ptr(), view_28.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #405
        SetMaskNorm();  // #405
        ResetMask();  // #405
        PipeBarrier<PIPE_V>();  // #406
        const Tensor<float, Position::UB> view_29 = normal;  // #407
        const Tensor<float, Position::UB> view_30 = points[256];  // #408
        const Tensor<float, Position::UB> view_31 = points[512];  // #409
        const Tensor<float, Position::UB> view_32 = points[320];  // #410
        const Tensor<float, Position::UB> view_33 = points[448];  // #411
        const Tensor<float, Position::UB> view_34 = work;  // #412
        SetMaskCount();  // #413
        SetVectorMask(64);  // #413
        vmul(view_34.ptr(), view_30.ptr(), view_31.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #413
        SetMaskNorm();  // #413
        ResetMask();  // #413
        const Tensor<float, Position::UB> view_35 = work[64];  // #414
        PipeBarrier<PIPE_V>();  // c220: V-V hazard #415
        SetMaskCount();  // #415
        SetVectorMask(64);  // #415
        vmul(view_35.ptr(), view_32.ptr(), view_33.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #415
        SetMaskNorm();  // #415
        ResetMask();  // #415
        PipeBarrier<PIPE_V>();  // #416
        const Tensor<float, Position::UB> view_36 = work;  // #417
        const Tensor<float, Position::UB> view_37 = work[64];  // #418
        SetMaskCount();  // #419
        SetVectorMask(64);  // #419
        vsub(view_29.ptr(), view_36.ptr(), view_37.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #419
        SetMaskNorm();  // #419
        ResetMask();  // #419
        PipeBarrier<PIPE_V>();  // #420
        const Tensor<float, Position::UB> view_38 = normal[64];  // #421
        const Tensor<float, Position::UB> view_39 = points[320];  // #422
        const Tensor<float, Position::UB> view_40 = points[384];  // #423
        const Tensor<float, Position::UB> view_41 = points[192];  // #424
        const Tensor<float, Position::UB> view_42 = points[512];  // #425
        const Tensor<float, Position::UB> view_43 = work;  // #426
        SetMaskCount();  // #427
        SetVectorMask(64);  // #427
        vmul(view_43.ptr(), view_39.ptr(), view_40.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #427
        SetMaskNorm();  // #427
        ResetMask();  // #427
        const Tensor<float, Position::UB> view_44 = work[64];  // #428
        PipeBarrier<PIPE_V>();  // c220: V-V hazard #429
        SetMaskCount();  // #429
        SetVectorMask(64);  // #429
        vmul(view_44.ptr(), view_41.ptr(), view_42.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #429
        SetMaskNorm();  // #429
        ResetMask();  // #429
        PipeBarrier<PIPE_V>();  // #430
        const Tensor<float, Position::UB> view_45 = work;  // #431
        const Tensor<float, Position::UB> view_46 = work[64];  // #432
        SetMaskCount();  // #433
        SetVectorMask(64);  // #433
        vsub(view_38.ptr(), view_45.ptr(), view_46.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #433
        SetMaskNorm();  // #433
        ResetMask();  // #433
        PipeBarrier<PIPE_V>();  // #434
        const Tensor<float, Position::UB> view_47 = normal[128];  // #435
        const Tensor<float, Position::UB> view_48 = points[192];  // #436
        const Tensor<float, Position::UB> view_49 = points[448];  // #437
        const Tensor<float, Position::UB> view_50 = points[256];  // #438
        const Tensor<float, Position::UB> view_51 = points[384];  // #439
        const Tensor<float, Position::UB> view_52 = work;  // #440
        SetMaskCount();  // #441
        SetVectorMask(64);  // #441
        vmul(view_52.ptr(), view_48.ptr(), view_49.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #441
        SetMaskNorm();  // #441
        ResetMask();  // #441
        const Tensor<float, Position::UB> view_53 = work[64];  // #442
        PipeBarrier<PIPE_V>();  // c220: V-V hazard #443
        SetMaskCount();  // #443
        SetVectorMask(64);  // #443
        vmul(view_53.ptr(), view_50.ptr(), view_51.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #443
        SetMaskNorm();  // #443
        ResetMask();  // #443
        PipeBarrier<PIPE_V>();  // #444
        const Tensor<float, Position::UB> view_54 = work;  // #445
        const Tensor<float, Position::UB> view_55 = work[64];  // #446
        SetMaskCount();  // #447
        SetVectorMask(64);  // #447
        vsub(view_47.ptr(), view_54.ptr(), view_55.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #447
        SetMaskNorm();  // #447
        ResetMask();  // #447
        PipeBarrier<PIPE_V>();  // #448
        const Tensor<float, Position::UB> view_56 = floats[192];  // #449
        const Tensor<float, Position::UB> view_57 = work;  // #450
        const Tensor<float, Position::UB> view_58 = normal;  // #451
        const Tensor<float, Position::UB> view_59 = normal;  // #452
        SetMaskCount();  // #453
        SetVectorMask(64);  // #453
        vmul(view_57.ptr(), view_58.ptr(), view_59.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #453
        SetMaskNorm();  // #453
        ResetMask();  // #453
        const Tensor<float, Position::UB> view_60 = work[64];  // #454
        const Tensor<float, Position::UB> view_61 = normal[64];  // #455
        const Tensor<float, Position::UB> view_62 = normal[64];  // #456
        PipeBarrier<PIPE_V>();  // c220: V-V hazard #457
        SetMaskCount();  // #457
        SetVectorMask(64);  // #457
        vmul(view_60.ptr(), view_61.ptr(), view_62.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #457
        SetMaskNorm();  // #457
        ResetMask();  // #457
        const Tensor<float, Position::UB> view_63 = work[128];  // #458
        const Tensor<float, Position::UB> view_64 = normal[128];  // #459
        const Tensor<float, Position::UB> view_65 = normal[128];  // #460
        PipeBarrier<PIPE_V>();  // c220: V-V hazard #461
        SetMaskCount();  // #461
        SetVectorMask(64);  // #461
        vmul(view_63.ptr(), view_64.ptr(), view_65.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #461
        SetMaskNorm();  // #461
        ResetMask();  // #461
        PipeBarrier<PIPE_V>();  // #462
        const Tensor<float, Position::UB> view_66 = work;  // #463
        const Tensor<float, Position::UB> view_67 = work[64];  // #464
        SetMaskCount();  // #465
        SetVectorMask(64);  // #465
        vadd(view_56.ptr(), view_66.ptr(), view_67.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #465
        SetMaskNorm();  // #465
        ResetMask();  // #465
        PipeBarrier<PIPE_V>();  // #466
        const Tensor<float, Position::UB> view_68 = work[128];  // #467
        SetMaskCount();  // #468
        SetVectorMask(64);  // #468
        vadd(view_56.ptr(), view_56.ptr(), view_68.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #468
        SetMaskNorm();  // #468
        ResetMask();  // #468
        PipeBarrier<PIPE_V>();  // #469
        SetMaskCount();  // #470
        SetVectorMask(64);  // #470
        vsqrt(view_56.ptr(), view_56.ptr(), (uint8_t)(1), (uint16_t)1, (uint16_t)1, (uint8_t)0, (uint8_t)0);  // #470
        SetMaskNorm();  // #470
        ResetMask();  // #470
        PipeBarrier<PIPE_V>();  // #471
        SetMaskCount();  // #472
        SetVectorMask(64);  // #472
        vmaxs(view_56.ptr(), view_56.ptr(), (float)(1e-12f), (uint8_t)(1), (uint16_t)1, (uint16_t)1, (uint8_t)0, (uint8_t)0, false, false);  // #472
        SetMaskNorm();  // #472
        ResetMask();  // #472
        PipeBarrier<PIPE_V>();  // #473
        const Tensor<float, Position::UB> view_69 = delta;  // #474
        const Tensor<float, Position::UB> view_70 = normal;  // #475
        SetMaskCount();  // #476
        SetVectorMask(64);  // #476
        vdiv(view_69.ptr(), view_70.ptr(), view_56.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #476
        SetMaskNorm();  // #476
        ResetMask();  // #476
        const Tensor<float, Position::UB> view_71 = delta[64];  // #477
        const Tensor<float, Position::UB> view_72 = normal[64];  // #478
        PipeBarrier<PIPE_V>();  // c220: V-V hazard #479
        SetMaskCount();  // #479
        SetVectorMask(64);  // #479
        vdiv(view_71.ptr(), view_72.ptr(), view_56.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #479
        SetMaskNorm();  // #479
        ResetMask();  // #479
        const Tensor<float, Position::UB> view_73 = delta[128];  // #480
        const Tensor<float, Position::UB> view_74 = normal[128];  // #481
        PipeBarrier<PIPE_V>();  // c220: V-V hazard #482
        SetMaskCount();  // #482
        SetVectorMask(64);  // #482
        vdiv(view_73.ptr(), view_74.ptr(), view_56.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #482
        SetMaskNorm();  // #482
        ResetMask();  // #482
        PipeBarrier<PIPE_V>();  // #483
        const Tensor<float, Position::UB> view_75 = work;  // #484
        const Tensor<float, Position::UB> view_76 = delta;  // #485
        SetMaskCount();  // #486
        SetVectorMask(64);  // #486
        vmuls(view_75.ptr(), view_76.ptr(), (float)(load), (uint8_t)(1), (uint16_t)1, (uint16_t)1, (uint16_t)0, (uint16_t)0);  // #486
        SetMaskNorm();  // #486
        ResetMask();  // #486
        const Tensor<float, Position::UB> view_77 = work[64];  // #487
        const Tensor<float, Position::UB> view_78 = delta[64];  // #488
        PipeBarrier<PIPE_V>();  // c220: V-V hazard #489
        SetMaskCount();  // #489
        SetVectorMask(64);  // #489
        vmuls(view_77.ptr(), view_78.ptr(), (float)(load_1), (uint8_t)(1), (uint16_t)1, (uint16_t)1, (uint16_t)0, (uint16_t)0);  // #489
        SetMaskNorm();  // #489
        ResetMask();  // #489
        const Tensor<float, Position::UB> view_79 = work[128];  // #490
        const Tensor<float, Position::UB> view_80 = delta[128];  // #491
        PipeBarrier<PIPE_V>();  // c220: V-V hazard #492
        SetMaskCount();  // #492
        SetVectorMask(64);  // #492
        vmuls(view_79.ptr(), view_80.ptr(), (float)(load_2), (uint8_t)(1), (uint16_t)1, (uint16_t)1, (uint16_t)0, (uint16_t)0);  // #492
        SetMaskNorm();  // #492
        ResetMask();  // #492
        PipeBarrier<PIPE_V>();  // #493
        const Tensor<float, Position::UB> view_81 = work;  // #494
        const Tensor<float, Position::UB> view_82 = work[64];  // #495
        SetMaskCount();  // #496
        SetVectorMask(64);  // #496
        vadd(view_56.ptr(), view_81.ptr(), view_82.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #496
        SetMaskNorm();  // #496
        ResetMask();  // #496
        PipeBarrier<PIPE_V>();  // #497
        const Tensor<float, Position::UB> view_83 = work[128];  // #498
        SetMaskCount();  // #499
        SetVectorMask(64);  // #499
        vadd(view_56.ptr(), view_56.ptr(), view_83.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #499
        SetMaskNorm();  // #499
        ResetMask();  // #499
        PipeBarrier<PIPE_V>();  // #500
        SetMaskCount();  // #501
        SetVectorMask(64);  // #501
        vabs(view_56.ptr(), view_56.ptr(), (uint8_t)(1), (uint16_t)1, (uint16_t)1, (uint8_t)0, (uint8_t)0);  // #501
        SetMaskNorm();  // #501
        ResetMask();  // #501
        PipeBarrier<PIPE_V>();  // #502
        SetMaskCount();  // #503
        SetVectorMask(64);  // #503
        vmuls(view_56.ptr(), view_56.ptr(), (float)(0.7f), (uint8_t)(1), (uint16_t)1, (uint16_t)1, (uint16_t)0, (uint16_t)0);  // #503
        SetMaskNorm();  // #503
        ResetMask();  // #503
        PipeBarrier<PIPE_V>();  // #504
        SetMaskCount();  // #505
        SetVectorMask(64);  // #505
        vadds(view_56.ptr(), view_56.ptr(), (float)(0.3f), (uint8_t)(1), (uint16_t)1, (uint16_t)1, (uint16_t)0, (uint16_t)0);  // #505
        SetMaskNorm();  // #505
        ResetMask();  // #505
        PipeBarrier<PIPE_V>();  // #506
        const Tensor<float, Position::UB> view_84 = terms;  // #507
        const Tensor<float, Position::UB> view_85 = work;  // #508
        const Tensor<float, Position::UB> view_86 = points[192];  // #509
        const Tensor<float, Position::UB> view_87 = points[192];  // #510
        SetMaskCount();  // #511
        SetVectorMask(64);  // #511
        vmul(view_85.ptr(), view_86.ptr(), view_87.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #511
        SetMaskNorm();  // #511
        ResetMask();  // #511
        const Tensor<float, Position::UB> view_88 = work[64];  // #512
        const Tensor<float, Position::UB> view_89 = points[256];  // #513
        const Tensor<float, Position::UB> view_90 = points[256];  // #514
        PipeBarrier<PIPE_V>();  // c220: V-V hazard #515
        SetMaskCount();  // #515
        SetVectorMask(64);  // #515
        vmul(view_88.ptr(), view_89.ptr(), view_90.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #515
        SetMaskNorm();  // #515
        ResetMask();  // #515
        const Tensor<float, Position::UB> view_91 = work[128];  // #516
        const Tensor<float, Position::UB> view_92 = points[320];  // #517
        const Tensor<float, Position::UB> view_93 = points[320];  // #518
        PipeBarrier<PIPE_V>();  // c220: V-V hazard #519
        SetMaskCount();  // #519
        SetVectorMask(64);  // #519
        vmul(view_91.ptr(), view_92.ptr(), view_93.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #519
        SetMaskNorm();  // #519
        ResetMask();  // #519
        PipeBarrier<PIPE_V>();  // #520
        const Tensor<float, Position::UB> view_94 = work;  // #521
        const Tensor<float, Position::UB> view_95 = work[64];  // #522
        SetMaskCount();  // #523
        SetVectorMask(64);  // #523
        vadd(view_84.ptr(), view_94.ptr(), view_95.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #523
        SetMaskNorm();  // #523
        ResetMask();  // #523
        PipeBarrier<PIPE_V>();  // #524
        const Tensor<float, Position::UB> view_96 = work[128];  // #525
        SetMaskCount();  // #526
        SetVectorMask(64);  // #526
        vadd(view_84.ptr(), view_84.ptr(), view_96.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #526
        SetMaskNorm();  // #526
        ResetMask();  // #526
        PipeBarrier<PIPE_V>();  // #527
        const Tensor<float, Position::UB> view_97 = terms[64];  // #528
        const Tensor<float, Position::UB> view_98 = work;  // #529
        const Tensor<float, Position::UB> view_99 = points[192];  // #530
        const Tensor<float, Position::UB> view_100 = points[384];  // #531
        SetMaskCount();  // #532
        SetVectorMask(64);  // #532
        vmul(view_98.ptr(), view_99.ptr(), view_100.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #532
        SetMaskNorm();  // #532
        ResetMask();  // #532
        const Tensor<float, Position::UB> view_101 = work[64];  // #533
        const Tensor<float, Position::UB> view_102 = points[256];  // #534
        const Tensor<float, Position::UB> view_103 = points[448];  // #535
        PipeBarrier<PIPE_V>();  // c220: V-V hazard #536
        SetMaskCount();  // #536
        SetVectorMask(64);  // #536
        vmul(view_101.ptr(), view_102.ptr(), view_103.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #536
        SetMaskNorm();  // #536
        ResetMask();  // #536
        const Tensor<float, Position::UB> view_104 = work[128];  // #537
        const Tensor<float, Position::UB> view_105 = points[320];  // #538
        const Tensor<float, Position::UB> view_106 = points[512];  // #539
        PipeBarrier<PIPE_V>();  // c220: V-V hazard #540
        SetMaskCount();  // #540
        SetVectorMask(64);  // #540
        vmul(view_104.ptr(), view_105.ptr(), view_106.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #540
        SetMaskNorm();  // #540
        ResetMask();  // #540
        PipeBarrier<PIPE_V>();  // #541
        const Tensor<float, Position::UB> view_107 = work;  // #542
        const Tensor<float, Position::UB> view_108 = work[64];  // #543
        SetMaskCount();  // #544
        SetVectorMask(64);  // #544
        vadd(view_97.ptr(), view_107.ptr(), view_108.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #544
        SetMaskNorm();  // #544
        ResetMask();  // #544
        PipeBarrier<PIPE_V>();  // #545
        const Tensor<float, Position::UB> view_109 = work[128];  // #546
        SetMaskCount();  // #547
        SetVectorMask(64);  // #547
        vadd(view_97.ptr(), view_97.ptr(), view_109.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #547
        SetMaskNorm();  // #547
        ResetMask();  // #547
        PipeBarrier<PIPE_V>();  // #548
        const Tensor<float, Position::UB> view_npub = terms[128];  // #549
        const Tensor<float, Position::UB> view_111 = work;  // #550
        const Tensor<float, Position::UB> view_112 = points[384];  // #551
        const Tensor<float, Position::UB> view_113 = points[384];  // #552
        SetMaskCount();  // #553
        SetVectorMask(64);  // #553
        vmul(view_111.ptr(), view_112.ptr(), view_113.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #553
        SetMaskNorm();  // #553
        ResetMask();  // #553
        const Tensor<float, Position::UB> view_114 = work[64];  // #554
        const Tensor<float, Position::UB> view_115 = points[448];  // #555
        const Tensor<float, Position::UB> view_116 = points[448];  // #556
        PipeBarrier<PIPE_V>();  // c220: V-V hazard #557
        SetMaskCount();  // #557
        SetVectorMask(64);  // #557
        vmul(view_114.ptr(), view_115.ptr(), view_116.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #557
        SetMaskNorm();  // #557
        ResetMask();  // #557
        const Tensor<float, Position::UB> view_117 = work[128];  // #558
        const Tensor<float, Position::UB> view_118 = points[512];  // #559
        const Tensor<float, Position::UB> view_119 = points[512];  // #560
        PipeBarrier<PIPE_V>();  // c220: V-V hazard #561
        SetMaskCount();  // #561
        SetVectorMask(64);  // #561
        vmul(view_117.ptr(), view_118.ptr(), view_119.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #561
        SetMaskNorm();  // #561
        ResetMask();  // #561
        PipeBarrier<PIPE_V>();  // #562
        const Tensor<float, Position::UB> view_120 = work;  // #563
        const Tensor<float, Position::UB> view_121 = work[64];  // #564
        SetMaskCount();  // #565
        SetVectorMask(64);  // #565
        vadd(view_npub.ptr(), view_120.ptr(), view_121.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #565
        SetMaskNorm();  // #565
        ResetMask();  // #565
        PipeBarrier<PIPE_V>();  // #566
        const Tensor<float, Position::UB> view_122 = work[128];  // #567
        SetMaskCount();  // #568
        SetVectorMask(64);  // #568
        vadd(view_npub.ptr(), view_npub.ptr(), view_122.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #568
        SetMaskNorm();  // #568
        ResetMask();  // #568
        PipeBarrier<PIPE_V>();  // #569
        const Tensor<float, Position::UB> view_123 = terms[192];  // #570
        const Tensor<float, Position::UB> view_124 = terms;  // #571
        const Tensor<float, Position::UB> view_125 = terms[128];  // #572
        const Tensor<float, Position::UB> view_126 = terms[64];  // #573
        const Tensor<float, Position::UB> view_127 = terms[64];  // #574
        const Tensor<float, Position::UB> view_128 = work;  // #575
        SetMaskCount();  // #576
        SetVectorMask(64);  // #576
        vmul(view_128.ptr(), view_124.ptr(), view_125.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #576
        SetMaskNorm();  // #576
        ResetMask();  // #576
        const Tensor<float, Position::UB> view_129 = work[64];  // #577
        PipeBarrier<PIPE_V>();  // c220: V-V hazard #578
        SetMaskCount();  // #578
        SetVectorMask(64);  // #578
        vmul(view_129.ptr(), view_126.ptr(), view_127.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #578
        SetMaskNorm();  // #578
        ResetMask();  // #578
        PipeBarrier<PIPE_V>();  // #579
        const Tensor<float, Position::UB> view_130 = work;  // #580
        const Tensor<float, Position::UB> view_131 = work[64];  // #581
        SetMaskCount();  // #582
        SetVectorMask(64);  // #582
        vsub(view_123.ptr(), view_130.ptr(), view_131.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #582
        SetMaskNorm();  // #582
        ResetMask();  // #582
        PipeBarrier<PIPE_V>();  // #583
        const Tensor<float, Position::UB> view_132 = terms[256];  // #584
        const Tensor<float, Position::UB> view_133 = work;  // #585
        const Tensor<float, Position::UB> view_134 = normal;  // #586
        const Tensor<float, Position::UB> view_135 = points;  // #587
        SetMaskCount();  // #588
        SetVectorMask(64);  // #588
        vmul(view_133.ptr(), view_134.ptr(), view_135.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #588
        SetMaskNorm();  // #588
        ResetMask();  // #588
        const Tensor<float, Position::UB> view_136 = work[64];  // #589
        const Tensor<float, Position::UB> view_137 = normal[64];  // #590
        const Tensor<float, Position::UB> view_138 = points[64];  // #591
        PipeBarrier<PIPE_V>();  // c220: V-V hazard #592
        SetMaskCount();  // #592
        SetVectorMask(64);  // #592
        vmul(view_136.ptr(), view_137.ptr(), view_138.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #592
        SetMaskNorm();  // #592
        ResetMask();  // #592
        const Tensor<float, Position::UB> view_139 = work[128];  // #593
        const Tensor<float, Position::UB> view_140 = normal[128];  // #594
        const Tensor<float, Position::UB> view_141 = points[128];  // #595
        PipeBarrier<PIPE_V>();  // c220: V-V hazard #596
        SetMaskCount();  // #596
        SetVectorMask(64);  // #596
        vmul(view_139.ptr(), view_140.ptr(), view_141.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #596
        SetMaskNorm();  // #596
        ResetMask();  // #596
        PipeBarrier<PIPE_V>();  // #597
        const Tensor<float, Position::UB> view_142 = work;  // #598
        const Tensor<float, Position::UB> view_143 = work[64];  // #599
        SetMaskCount();  // #600
        SetVectorMask(64);  // #600
        vadd(view_132.ptr(), view_142.ptr(), view_143.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #600
        SetMaskNorm();  // #600
        ResetMask();  // #600
        PipeBarrier<PIPE_V>();  // #601
        const Tensor<float, Position::UB> view_144 = work[128];  // #602
        SetMaskCount();  // #603
        SetVectorMask(64);  // #603
        vadd(view_132.ptr(), view_132.ptr(), view_144.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #603
        SetMaskNorm();  // #603
        ResetMask();  // #603
        PipeBarrier<PIPE_V>();  // #604
        const Tensor<float, Position::UB> view_145 = floats[640];  // #605
        const Tensor<float, Position::UB> view_146 = screen_rays;  // #606
        const Tensor<float, Position::UB> view_147 = screen_rays[64];  // #607
        const Tensor<float, Position::UB> view_148 = work;  // #608
        const Tensor<float, Position::UB> view_149 = normal;  // #609
        SetMaskCount();  // #610
        SetVectorMask(64);  // #610
        vmul(view_148.ptr(), view_149.ptr(), view_146.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #610
        SetMaskNorm();  // #610
        ResetMask();  // #610
        const Tensor<float, Position::UB> view_150 = work[64];  // #611
        const Tensor<float, Position::UB> view_151 = normal[64];  // #612
        PipeBarrier<PIPE_V>();  // c220: V-V hazard #613
        SetMaskCount();  // #613
        SetVectorMask(64);  // #613
        vmul(view_150.ptr(), view_151.ptr(), view_147.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #613
        SetMaskNorm();  // #613
        ResetMask();  // #613
        PipeBarrier<PIPE_V>();  // #614
        const Tensor<float, Position::UB> view_152 = work;  // #615
        const Tensor<float, Position::UB> view_153 = work[64];  // #616
        SetMaskCount();  // #617
        SetVectorMask(64);  // #617
        vadd(view_145.ptr(), view_152.ptr(), view_153.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #617
        SetMaskNorm();  // #617
        ResetMask();  // #617
        PipeBarrier<PIPE_V>();  // #618
        const Tensor<float, Position::UB> view_154 = normal[128];  // #619
        SetMaskCount();  // #620
        SetVectorMask(64);  // #620
        vadd(view_145.ptr(), view_145.ptr(), view_154.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #620
        SetMaskNorm();  // #620
        ResetMask();  // #620
        PipeBarrier<PIPE_V>();  // #621
        const Tensor<float, Position::UB> view_155 = floats[704];  // #622
        const Tensor<float, Position::UB> view_156 = screen_rays[128];  // #623
        const Tensor<float, Position::UB> view_157 = screen_rays[64];  // #624
        const Tensor<float, Position::UB> view_158 = work;  // #625
        const Tensor<float, Position::UB> view_159 = normal;  // #626
        SetMaskCount();  // #627
        SetVectorMask(64);  // #627
        vmul(view_158.ptr(), view_159.ptr(), view_156.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #627
        SetMaskNorm();  // #627
        ResetMask();  // #627
        const Tensor<float, Position::UB> view_160 = work[64];  // #628
        const Tensor<float, Position::UB> view_161 = normal[64];  // #629
        PipeBarrier<PIPE_V>();  // c220: V-V hazard #630
        SetMaskCount();  // #630
        SetVectorMask(64);  // #630
        vmul(view_160.ptr(), view_161.ptr(), view_157.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #630
        SetMaskNorm();  // #630
        ResetMask();  // #630
        PipeBarrier<PIPE_V>();  // #631
        const Tensor<float, Position::UB> view_162 = work;  // #632
        const Tensor<float, Position::UB> view_163 = work[64];  // #633
        SetMaskCount();  // #634
        SetVectorMask(64);  // #634
        vadd(view_155.ptr(), view_162.ptr(), view_163.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #634
        SetMaskNorm();  // #634
        ResetMask();  // #634
        PipeBarrier<PIPE_V>();  // #635
        const Tensor<float, Position::UB> view_164 = normal[128];  // #636
        SetMaskCount();  // #637
        SetVectorMask(64);  // #637
        vadd(view_155.ptr(), view_155.ptr(), view_164.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #637
        SetMaskNorm();  // #637
        ResetMask();  // #637
        PipeBarrier<PIPE_V>();  // #638
        const Tensor<float, Position::UB> view_165 = floats[768];  // #639
        const Tensor<float, Position::UB> view_166 = screen_rays;  // #640
        const Tensor<float, Position::UB> view_167 = screen_rays[192];  // #641
        const Tensor<float, Position::UB> view_npuc = work;  // #642
        const Tensor<float, Position::UB> view_169 = normal;  // #643
        SetMaskCount();  // #644
        SetVectorMask(64);  // #644
        vmul(view_npuc.ptr(), view_169.ptr(), view_166.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #644
        SetMaskNorm();  // #644
        ResetMask();  // #644
        const Tensor<float, Position::UB> view_170 = work[64];  // #645
        const Tensor<float, Position::UB> view_171 = normal[64];  // #646
        PipeBarrier<PIPE_V>();  // c220: V-V hazard #647
        SetMaskCount();  // #647
        SetVectorMask(64);  // #647
        vmul(view_170.ptr(), view_171.ptr(), view_167.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #647
        SetMaskNorm();  // #647
        ResetMask();  // #647
        PipeBarrier<PIPE_V>();  // #648
        const Tensor<float, Position::UB> view_172 = work;  // #649
        const Tensor<float, Position::UB> view_173 = work[64];  // #650
        SetMaskCount();  // #651
        SetVectorMask(64);  // #651
        vadd(view_165.ptr(), view_172.ptr(), view_173.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #651
        SetMaskNorm();  // #651
        ResetMask();  // #651
        PipeBarrier<PIPE_V>();  // #652
        const Tensor<float, Position::UB> view_174 = normal[128];  // #653
        SetMaskCount();  // #654
        SetVectorMask(64);  // #654
        vadd(view_165.ptr(), view_165.ptr(), view_174.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #654
        SetMaskNorm();  // #654
        ResetMask();  // #654
        PipeBarrier<PIPE_V>();  // #655
        PipeBarrier<PIPE_ALL>();  // #656
        int32_t invalid_ray_3_state = 0;  // #1344
        for (int32_t lane_2 = 0; lane_2 < 64; lane_2 += 1) {  // #1403
            const int32_t invalid_ray_carry = (int32_t)(invalid_ray_3_state);  // #1345
            const float d = terms.load(lane_2 + 192);  // #659 #660
            const bool cmp_6 = d > 0.0f;  // #661
            float choice_1_state = 0.0f;  // #1346
            if (cmp_6) {  // #664
                choice_1_state = d;  // #1347
            } else {
                choice_1_state = 1.0f;  // #1348
            }
            const float choice_1 = (float)(choice_1_state);  // #1349
            terms.store(lane_2 + 320, (float)(choice_1));  // #666 #667
            const float nr = floats.load(lane_2 + 640);  // #669 #670
            const bool cmp_7 = nr != 0.0f;  // #671
            bool finite_nonzero_state = false;  // #1350
            if (cmp_7) {  // #679
                const bool cmp_8 = nr >= -3.4028234663852886e+38f;  // #672
                bool choice_2_state = false;  // #1351
                if (cmp_8) {  // #676
                    choice_2_state = nr <= 3.4028234663852886e+38f;  // #673 #1352
                } else {
                    choice_2_state = cmp_8;  // #1353
                }
                finite_nonzero_state = (bool)(choice_2_state);  // #1354 #1355
            } else {
                finite_nonzero_state = cmp_7;  // #1356
            }
            const bool finite_nonzero = (bool)(finite_nonzero_state);  // #1357
            float choice_3_state = 0.0f;  // #1358
            if (finite_nonzero) {  // #682
                choice_3_state = nr;  // #1359
            } else {
                choice_3_state = 1.0f;  // #1360
            }
            const float choice_3 = (float)(choice_3_state);  // #1361
            safe_rays.store(lane_2, (float)(choice_3));  // #684
            const bool bad = !(finite_nonzero);  // #685
            const float nr_1 = floats.load(lane_2 + 704);  // #687 #688
            const bool cmp_10 = nr_1 != 0.0f;  // #689
            bool finite_nonzero_1_state = false;  // #1362
            if (cmp_10) {  // #697
                const bool cmp_11 = nr_1 >= -3.4028234663852886e+38f;  // #690
                bool choice_4_state = false;  // #1363
                if (cmp_11) {  // #694
                    choice_4_state = nr_1 <= 3.4028234663852886e+38f;  // #691 #1364
                } else {
                    choice_4_state = cmp_11;  // #1365
                }
                finite_nonzero_1_state = (bool)(choice_4_state);  // #1366 #1367
            } else {
                finite_nonzero_1_state = cmp_10;  // #1368
            }
            const bool finite_nonzero_1 = (bool)(finite_nonzero_1_state);  // #1369
            float choice_5_state = 0.0f;  // #1370
            if (finite_nonzero_1) {  // #700
                choice_5_state = nr_1;  // #1371
            } else {
                choice_5_state = 1.0f;  // #1372
            }
            const float choice_5 = (float)(choice_5_state);  // #1373
            safe_rays.store(lane_2 + 64, (float)(choice_5));  // #702 #703
            bool bad_1_state = false;  // #1374
            if (bad) {  // #707
                bad_1_state = bad;  // #1375
            } else {
                bad_1_state = !(finite_nonzero_1);  // #704 #1376
            }
            const bool bad_1 = (bool)(bad_1_state);  // #1377
            const float nr_2 = floats.load(lane_2 + 768);  // #709 #710
            const bool cmp_13 = nr_2 != 0.0f;  // #711
            bool finite_nonzero_2_state = false;  // #1378
            if (cmp_13) {  // #719
                const bool cmp_14 = nr_2 >= -3.4028234663852886e+38f;  // #712
                bool choice_6_state = false;  // #1379
                if (cmp_14) {  // #716
                    choice_6_state = nr_2 <= 3.4028234663852886e+38f;  // #713 #1380
                } else {
                    choice_6_state = cmp_14;  // #1381
                }
                finite_nonzero_2_state = (bool)(choice_6_state);  // #1382 #1383
            } else {
                finite_nonzero_2_state = cmp_13;  // #1384
            }
            const bool finite_nonzero_2 = (bool)(finite_nonzero_2_state);  // #1385
            float choice_7_state = 0.0f;  // #1386
            if (finite_nonzero_2) {  // #722
                choice_7_state = nr_2;  // #1387
            } else {
                choice_7_state = 1.0f;  // #1388
            }
            const float choice_7 = (float)(choice_7_state);  // #1389
            safe_rays.store(lane_2 + 128, (float)(choice_7));  // #724 #725
            bool bad_2_state = false;  // #1390
            if (bad_1) {  // #729
                bad_2_state = bad_1;  // #1391
            } else {
                bad_2_state = !(finite_nonzero_2);  // #726 #1392
            }
            const bool bad_2 = (bool)(bad_2_state);  // #1393
            bool choice_8_state = false;  // #1394
            if (bad_2) {  // #736
                choice_8_state = integers.load(lane_2 + 192) != 0LL;  // #731 #732 #733 #1395
            } else {
                choice_8_state = false;  // #1396
            }
            const bool choice_8 = (bool)(choice_8_state);  // #1397
            int32_t invalid_ray_2_state = 0;  // #1398
            if (choice_8) {  // #740
                invalid_ray_2_state = invalid_ray_carry + 1;  // #737 #1399
            } else {
                invalid_ray_2_state = invalid_ray_carry;  // #1400
            }
            invalid_ray_3_state = (int32_t)(invalid_ray_2_state);  // #1401 #1402
        }
        const int32_t invalid_ray_3 = (int32_t)(invalid_ray_3_state);  // #1404
        PipeBarrier<PIPE_ALL>();  // #743
        for (int32_t ray = 0; ray < 3; ray += 1) {  // #1422
            const bool cmp_17 = ray == 1;  // #744
            int32_t rx_state = 0;  // #1405
            if (cmp_17) {  // #747
                rx_state = 2;  // #1406
            } else {
                rx_state = 0;  // #1407
            }
            const int32_t rx = (int32_t)(rx_state);  // #1408
            const bool cmp_18 = ray == 2;  // #748
            int32_t ry_state = 0;  // #1409
            if (cmp_18) {  // #751
                ry_state = 3;  // #1410
            } else {
                ry_state = 1;  // #1411
            }
            const int32_t ry = (int32_t)(ry_state);  // #1412
            const Tensor<float, Position::UB> view_175 = screen_rays[(rx * 64)];  // #752
            const Tensor<float, Position::UB> view_176 = screen_rays[(ry * 64)];  // #753
            const Tensor<float, Position::UB> view_177 = safe_rays[(ray * 64)];  // #754
            const bool cmp_19 = ray == 0;  // #755
            const Tensor<float, Position::UB> view_178 = terms;  // #756
            const Tensor<float, Position::UB> view_179 = terms[64];  // #757
            const Tensor<float, Position::UB> view_180 = terms[128];  // #758
            const Tensor<float, Position::UB> view_181 = values;  // #759
            const Tensor<float, Position::UB> view_182 = values[64];  // #760
            const Tensor<float, Position::UB> view_183 = values[128];  // #761
            const Tensor<float, Position::UB> den = terms[320];  // #762
            const Tensor<float, Position::UB> view_184 = terms[256];  // #763
            PipeBarrier<PIPE_V>();  // c220: V-V hazard #764
            SetMaskCount();  // #764
            SetVectorMask(64);  // #764
            vdiv(view_183.ptr(), view_184.ptr(), view_177.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #764
            SetMaskNorm();  // #764
            ResetMask();  // #764
            PipeBarrier<PIPE_V>();  // #765
            const Tensor<float, Position::UB> view_185 = delta;  // #766
            SetMaskCount();  // #767
            SetVectorMask(64);  // #767
            vmul(view_185.ptr(), view_175.ptr(), view_183.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #767
            SetMaskNorm();  // #767
            ResetMask();  // #767
            const Tensor<float, Position::UB> view_186 = delta[64];  // #768
            PipeBarrier<PIPE_V>();  // c220: V-V hazard #769
            SetMaskCount();  // #769
            SetVectorMask(64);  // #769
            vmul(view_186.ptr(), view_176.ptr(), view_183.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #769
            SetMaskNorm();  // #769
            ResetMask();  // #769
            const Tensor<float, Position::UB> view_187 = delta[128];  // #770
            const Tensor<float, Position::UB> view_188 = points[128];  // #771
            PipeBarrier<PIPE_V>();  // c220: V-V hazard #772
            SetMaskCount();  // #772
            SetVectorMask(64);  // #772
            vsub(view_187.ptr(), view_183.ptr(), view_188.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #772
            SetMaskNorm();  // #772
            ResetMask();  // #772
            PipeBarrier<PIPE_V>();  // #773
            const Tensor<float, Position::UB> view_189 = delta;  // #774
            const Tensor<float, Position::UB> view_190 = delta;  // #775
            const Tensor<float, Position::UB> view_191 = points;  // #776
            SetMaskCount();  // #777
            SetVectorMask(64);  // #777
            vsub(view_189.ptr(), view_190.ptr(), view_191.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #777
            SetMaskNorm();  // #777
            ResetMask();  // #777
            const Tensor<float, Position::UB> view_192 = delta[64];  // #778
            const Tensor<float, Position::UB> view_193 = delta[64];  // #779
            const Tensor<float, Position::UB> view_194 = points[64];  // #780
            PipeBarrier<PIPE_V>();  // c220: V-V hazard #781
            SetMaskCount();  // #781
            SetVectorMask(64);  // #781
            vsub(view_192.ptr(), view_193.ptr(), view_194.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #781
            SetMaskNorm();  // #781
            ResetMask();  // #781
            PipeBarrier<PIPE_V>();  // #782
            const Tensor<float, Position::UB> view_195 = work;  // #783
            const Tensor<float, Position::UB> view_196 = delta;  // #784
            const Tensor<float, Position::UB> view_197 = points[192];  // #785
            SetMaskCount();  // #786
            SetVectorMask(64);  // #786
            vmul(view_195.ptr(), view_196.ptr(), view_197.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #786
            SetMaskNorm();  // #786
            ResetMask();  // #786
            const Tensor<float, Position::UB> view_198 = work[64];  // #787
            const Tensor<float, Position::UB> view_199 = delta[64];  // #788
            const Tensor<float, Position::UB> view_200 = points[256];  // #789
            PipeBarrier<PIPE_V>();  // c220: V-V hazard #790
            SetMaskCount();  // #790
            SetVectorMask(64);  // #790
            vmul(view_198.ptr(), view_199.ptr(), view_200.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #790
            SetMaskNorm();  // #790
            ResetMask();  // #790
            const Tensor<float, Position::UB> view_201 = work[128];  // #791
            const Tensor<float, Position::UB> view_202 = delta[128];  // #792
            const Tensor<float, Position::UB> view_203 = points[320];  // #793
            PipeBarrier<PIPE_V>();  // c220: V-V hazard #794
            SetMaskCount();  // #794
            SetVectorMask(64);  // #794
            vmul(view_201.ptr(), view_202.ptr(), view_203.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #794
            SetMaskNorm();  // #794
            ResetMask();  // #794
            PipeBarrier<PIPE_V>();  // #795
            const Tensor<float, Position::UB> view_204 = work;  // #796
            const Tensor<float, Position::UB> view_205 = work[64];  // #797
            SetMaskCount();  // #798
            SetVectorMask(64);  // #798
            vadd(view_181.ptr(), view_204.ptr(), view_205.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #798
            SetMaskNorm();  // #798
            ResetMask();  // #798
            PipeBarrier<PIPE_V>();  // #799
            const Tensor<float, Position::UB> view_206 = work[128];  // #800
            SetMaskCount();  // #801
            SetVectorMask(64);  // #801
            vadd(view_181.ptr(), view_181.ptr(), view_206.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #801
            SetMaskNorm();  // #801
            ResetMask();  // #801
            PipeBarrier<PIPE_V>();  // #802
            const Tensor<float, Position::UB> view_207 = work;  // #803
            const Tensor<float, Position::UB> view_208 = delta;  // #804
            const Tensor<float, Position::UB> view_209 = points[384];  // #805
            SetMaskCount();  // #806
            SetVectorMask(64);  // #806
            vmul(view_207.ptr(), view_208.ptr(), view_209.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #806
            SetMaskNorm();  // #806
            ResetMask();  // #806
            const Tensor<float, Position::UB> view_210 = work[64];  // #807
            const Tensor<float, Position::UB> view_211 = delta[64];  // #808
            const Tensor<float, Position::UB> view_212 = points[448];  // #809
            PipeBarrier<PIPE_V>();  // c220: V-V hazard #810
            SetMaskCount();  // #810
            SetVectorMask(64);  // #810
            vmul(view_210.ptr(), view_211.ptr(), view_212.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #810
            SetMaskNorm();  // #810
            ResetMask();  // #810
            const Tensor<float, Position::UB> view_213 = work[128];  // #811
            const Tensor<float, Position::UB> view_214 = delta[128];  // #812
            const Tensor<float, Position::UB> view_215 = points[512];  // #813
            PipeBarrier<PIPE_V>();  // c220: V-V hazard #814
            SetMaskCount();  // #814
            SetVectorMask(64);  // #814
            vmul(view_213.ptr(), view_214.ptr(), view_215.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #814
            SetMaskNorm();  // #814
            ResetMask();  // #814
            PipeBarrier<PIPE_V>();  // #815
            const Tensor<float, Position::UB> view_216 = work;  // #816
            const Tensor<float, Position::UB> view_217 = work[64];  // #817
            SetMaskCount();  // #818
            SetVectorMask(64);  // #818
            vadd(view_182.ptr(), view_216.ptr(), view_217.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #818
            SetMaskNorm();  // #818
            ResetMask();  // #818
            PipeBarrier<PIPE_V>();  // #819
            const Tensor<float, Position::UB> view_218 = work[128];  // #820
            SetMaskCount();  // #821
            SetVectorMask(64);  // #821
            vadd(view_182.ptr(), view_182.ptr(), view_218.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #821
            SetMaskNorm();  // #821
            ResetMask();  // #821
            PipeBarrier<PIPE_V>();  // #822
            const Tensor<float, Position::UB> view_219 = weights[64];  // #823
            const Tensor<float, Position::UB> view_220 = work;  // #824
            SetMaskCount();  // #825
            SetVectorMask(64);  // #825
            vmul(view_220.ptr(), view_180.ptr(), view_181.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #825
            SetMaskNorm();  // #825
            ResetMask();  // #825
            const Tensor<float, Position::UB> view_221 = work[64];  // #826
            PipeBarrier<PIPE_V>();  // c220: V-V hazard #827
            SetMaskCount();  // #827
            SetVectorMask(64);  // #827
            vmul(view_221.ptr(), view_179.ptr(), view_182.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #827
            SetMaskNorm();  // #827
            ResetMask();  // #827
            PipeBarrier<PIPE_V>();  // #828
            const Tensor<float, Position::UB> view_222 = work;  // #829
            const Tensor<float, Position::UB> view_223 = work[64];  // #830
            SetMaskCount();  // #831
            SetVectorMask(64);  // #831
            vsub(view_219.ptr(), view_222.ptr(), view_223.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #831
            SetMaskNorm();  // #831
            ResetMask();  // #831
            PipeBarrier<PIPE_V>();  // #832
            const Tensor<float, Position::UB> view_224 = weights[128];  // #833
            const Tensor<float, Position::UB> view_225 = work;  // #834
            SetMaskCount();  // #835
            SetVectorMask(64);  // #835
            vmul(view_225.ptr(), view_178.ptr(), view_182.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #835
            SetMaskNorm();  // #835
            ResetMask();  // #835
            const Tensor<float, Position::UB> view_226 = work[64];  // #836
            PipeBarrier<PIPE_V>();  // c220: V-V hazard #837
            SetMaskCount();  // #837
            SetVectorMask(64);  // #837
            vmul(view_226.ptr(), view_179.ptr(), view_181.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #837
            SetMaskNorm();  // #837
            ResetMask();  // #837
            PipeBarrier<PIPE_V>();  // #838
            const Tensor<float, Position::UB> view_npua = work;  // #839
            const Tensor<float, Position::UB> view_228 = work[64];  // #840
            SetMaskCount();  // #841
            SetVectorMask(64);  // #841
            vsub(view_224.ptr(), view_npua.ptr(), view_228.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #841
            SetMaskNorm();  // #841
            ResetMask();  // #841
            PipeBarrier<PIPE_V>();  // #842
            const Tensor<float, Position::UB> view_229 = weights[64];  // #843
            const Tensor<float, Position::UB> view_230 = weights[64];  // #844
            SetMaskCount();  // #845
            SetVectorMask(64);  // #845
            vdiv(view_229.ptr(), view_230.ptr(), den.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #845
            SetMaskNorm();  // #845
            ResetMask();  // #845
            const Tensor<float, Position::UB> view_231 = weights[128];  // #846
            const Tensor<float, Position::UB> view_232 = weights[128];  // #847
            PipeBarrier<PIPE_V>();  // c220: V-V hazard #848
            SetMaskCount();  // #848
            SetVectorMask(64);  // #848
            vdiv(view_231.ptr(), view_232.ptr(), den.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #848
            SetMaskNorm();  // #848
            ResetMask();  // #848
            PipeBarrier<PIPE_ALL>();  // #849
            for (int32_t lane_3 = 0; lane_3 < 64; lane_3 += 1) {  // #1421
                const float b = weights.load(lane_3 + 64);  // #851 #852
                const float c = weights.load(lane_3 + 128);  // #854 #855
                const bool not_2 = !(terms.load(lane_3 + 192) > 0.0f);  // #857 #858 #859 #860
                float b_1_state = 0.0f;  // #1413
                float c_1_state = 0.0f;  // #1414
                if (not_2) {  // #863
                    b_1_state = 0.3333333333333333f;  // #1415
                    c_1_state = 0.3333333333333333f;  // #1416
                } else {
                    b_1_state = b;  // #1417
                    c_1_state = c;  // #1418
                }
                const float b_1 = (float)(b_1_state);  // #1419
                const float c_1 = (float)(c_1_state);  // #1420
                weights.store(lane_3, (float)((1.0f - b_1) - c_1));  // #864 #865 #867
                weights.store(lane_3 + 64, (float)(b_1));  // #869 #870
                weights.store(lane_3 + 128, (float)(c_1));  // #872 #873
            }
            PipeBarrier<PIPE_ALL>();  // #876
            if (cmp_19) {  // #916
                const Tensor<float, Position::UB> view_233 = weights;  // #877
                const Tensor<float, Position::UB> view_234 = weights;  // #878
                SetMaskCount();  // #879
                SetVectorMask(64);  // #879
                vmaxs(view_233.ptr(), view_234.ptr(), (float)(0.0f), (uint8_t)(1), (uint16_t)1, (uint16_t)1, (uint8_t)0, (uint8_t)0, false, false);  // #879
                SetMaskNorm();  // #879
                ResetMask();  // #879
                const Tensor<float, Position::UB> view_235 = weights[64];  // #880
                const Tensor<float, Position::UB> view_236 = weights[64];  // #881
                PipeBarrier<PIPE_V>();  // c220: V-V hazard #882
                SetMaskCount();  // #882
                SetVectorMask(64);  // #882
                vmaxs(view_235.ptr(), view_236.ptr(), (float)(0.0f), (uint8_t)(1), (uint16_t)1, (uint16_t)1, (uint8_t)0, (uint8_t)0, false, false);  // #882
                SetMaskNorm();  // #882
                ResetMask();  // #882
                const Tensor<float, Position::UB> view_237 = weights[128];  // #883
                const Tensor<float, Position::UB> view_238 = weights[128];  // #884
                PipeBarrier<PIPE_V>();  // c220: V-V hazard #885
                SetMaskCount();  // #885
                SetVectorMask(64);  // #885
                vmaxs(view_237.ptr(), view_238.ptr(), (float)(0.0f), (uint8_t)(1), (uint16_t)1, (uint16_t)1, (uint8_t)0, (uint8_t)0, false, false);  // #885
                SetMaskNorm();  // #885
                ResetMask();  // #885
                PipeBarrier<PIPE_V>();  // #886
                const Tensor<float, Position::UB> view_239 = weights;  // #887
                const Tensor<float, Position::UB> view_240 = weights;  // #888
                SetMaskCount();  // #889
                SetVectorMask(64);  // #889
                vmins(view_239.ptr(), view_240.ptr(), (float)(1.0f), (uint8_t)(1), (uint16_t)1, (uint16_t)1, (uint8_t)0, (uint8_t)0, false, false);  // #889
                SetMaskNorm();  // #889
                ResetMask();  // #889
                const Tensor<float, Position::UB> view_241 = weights[64];  // #890
                const Tensor<float, Position::UB> view_242 = weights[64];  // #891
                PipeBarrier<PIPE_V>();  // c220: V-V hazard #892
                SetMaskCount();  // #892
                SetVectorMask(64);  // #892
                vmins(view_241.ptr(), view_242.ptr(), (float)(1.0f), (uint8_t)(1), (uint16_t)1, (uint16_t)1, (uint8_t)0, (uint8_t)0, false, false);  // #892
                SetMaskNorm();  // #892
                ResetMask();  // #892
                const Tensor<float, Position::UB> view_243 = weights[128];  // #893
                const Tensor<float, Position::UB> view_244 = weights[128];  // #894
                PipeBarrier<PIPE_V>();  // c220: V-V hazard #895
                SetMaskCount();  // #895
                SetVectorMask(64);  // #895
                vmins(view_243.ptr(), view_244.ptr(), (float)(1.0f), (uint8_t)(1), (uint16_t)1, (uint16_t)1, (uint8_t)0, (uint8_t)0, false, false);  // #895
                SetMaskNorm();  // #895
                ResetMask();  // #895
                PipeBarrier<PIPE_V>();  // #896
                const Tensor<float, Position::UB> view_245 = weights;  // #897
                const Tensor<float, Position::UB> view_246 = weights[64];  // #898
                SetMaskCount();  // #899
                SetVectorMask(64);  // #899
                vadd(view_183.ptr(), view_245.ptr(), view_246.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #899
                SetMaskNorm();  // #899
                ResetMask();  // #899
                PipeBarrier<PIPE_V>();  // #900
                const Tensor<float, Position::UB> view_247 = weights[128];  // #901
                SetMaskCount();  // #902
                SetVectorMask(64);  // #902
                vadd(view_183.ptr(), view_183.ptr(), view_247.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #902
                SetMaskNorm();  // #902
                ResetMask();  // #902
                PipeBarrier<PIPE_V>();  // #903
                SetMaskCount();  // #904
                SetVectorMask(64);  // #904
                vmaxs(view_183.ptr(), view_183.ptr(), (float)(1e-12f), (uint8_t)(1), (uint16_t)1, (uint16_t)1, (uint8_t)0, (uint8_t)0, false, false);  // #904
                SetMaskNorm();  // #904
                ResetMask();  // #904
                PipeBarrier<PIPE_V>();  // #905
                const Tensor<float, Position::UB> view_248 = weights;  // #906
                const Tensor<float, Position::UB> view_249 = weights;  // #907
                SetMaskCount();  // #908
                SetVectorMask(64);  // #908
                vdiv(view_248.ptr(), view_249.ptr(), view_183.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #908
                SetMaskNorm();  // #908
                ResetMask();  // #908
                const Tensor<float, Position::UB> view_250 = weights[64];  // #909
                const Tensor<float, Position::UB> view_251 = weights[64];  // #910
                PipeBarrier<PIPE_V>();  // c220: V-V hazard #911
                SetMaskCount();  // #911
                SetVectorMask(64);  // #911
                vdiv(view_250.ptr(), view_251.ptr(), view_183.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #911
                SetMaskNorm();  // #911
                ResetMask();  // #911
                const Tensor<float, Position::UB> view_252 = weights[128];  // #912
                const Tensor<float, Position::UB> view_253 = weights[128];  // #913
                PipeBarrier<PIPE_V>();  // c220: V-V hazard #914
                SetMaskCount();  // #914
                SetVectorMask(64);  // #914
                vdiv(view_252.ptr(), view_253.ptr(), view_183.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #914
                SetMaskNorm();  // #914
                ResetMask();  // #914
                PipeBarrier<PIPE_V>();  // #915
            }
            const Tensor<float, Position::UB> view_254 = floats[(((ray * 2) + 4) * 64)];  // #917 #918 #919
            const Tensor<float, Position::UB> view_255 = material;  // #920
            const Tensor<float, Position::UB> view_256 = work;  // #921
            const Tensor<float, Position::UB> view_257 = weights;  // #922
            const Tensor<float, Position::UB> view_258 = material;  // #923
            SetMaskCount();  // #924
            SetVectorMask(64);  // #924
            vmul(view_256.ptr(), view_257.ptr(), view_258.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #924
            SetMaskNorm();  // #924
            ResetMask();  // #924
            const Tensor<float, Position::UB> view_259 = work[64];  // #925
            const Tensor<float, Position::UB> view_260 = weights[64];  // #926
            const Tensor<float, Position::UB> view_261 = material[64];  // #927
            PipeBarrier<PIPE_V>();  // c220: V-V hazard #928
            SetMaskCount();  // #928
            SetVectorMask(64);  // #928
            vmul(view_259.ptr(), view_260.ptr(), view_261.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #928
            SetMaskNorm();  // #928
            ResetMask();  // #928
            const Tensor<float, Position::UB> view_262 = work[128];  // #929
            const Tensor<float, Position::UB> view_263 = weights[128];  // #930
            const Tensor<float, Position::UB> view_264 = material[128];  // #931
            PipeBarrier<PIPE_V>();  // c220: V-V hazard #932
            SetMaskCount();  // #932
            SetVectorMask(64);  // #932
            vmul(view_262.ptr(), view_263.ptr(), view_264.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #932
            SetMaskNorm();  // #932
            ResetMask();  // #932
            PipeBarrier<PIPE_V>();  // #933
            const Tensor<float, Position::UB> view_265 = work;  // #934
            const Tensor<float, Position::UB> view_266 = work[64];  // #935
            SetMaskCount();  // #936
            SetVectorMask(64);  // #936
            vadd(view_254.ptr(), view_265.ptr(), view_266.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #936
            SetMaskNorm();  // #936
            ResetMask();  // #936
            PipeBarrier<PIPE_V>();  // #937
            const Tensor<float, Position::UB> view_267 = work[128];  // #938
            SetMaskCount();  // #939
            SetVectorMask(64);  // #939
            vadd(view_254.ptr(), view_254.ptr(), view_267.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #939
            SetMaskNorm();  // #939
            ResetMask();  // #939
            PipeBarrier<PIPE_V>();  // #940
            const Tensor<float, Position::UB> view_268 = floats[(((ray * 2) + 5) * 64)];  // #941 #942 #943
            const Tensor<float, Position::UB> view_269 = material[192];  // #944
            const Tensor<float, Position::UB> view_270 = work;  // #945
            const Tensor<float, Position::UB> view_271 = weights;  // #946
            const Tensor<float, Position::UB> view_272 = material[192];  // #947
            SetMaskCount();  // #948
            SetVectorMask(64);  // #948
            vmul(view_270.ptr(), view_271.ptr(), view_272.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #948
            SetMaskNorm();  // #948
            ResetMask();  // #948
            const Tensor<float, Position::UB> view_273 = work[64];  // #949
            const Tensor<float, Position::UB> view_274 = weights[64];  // #950
            const Tensor<float, Position::UB> view_275 = material[256];  // #951
            PipeBarrier<PIPE_V>();  // c220: V-V hazard #952
            SetMaskCount();  // #952
            SetVectorMask(64);  // #952
            vmul(view_273.ptr(), view_274.ptr(), view_275.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #952
            SetMaskNorm();  // #952
            ResetMask();  // #952
            const Tensor<float, Position::UB> view_276 = work[128];  // #953
            const Tensor<float, Position::UB> view_277 = weights[128];  // #954
            const Tensor<float, Position::UB> view_278 = material[320];  // #955
            PipeBarrier<PIPE_V>();  // c220: V-V hazard #956
            SetMaskCount();  // #956
            SetVectorMask(64);  // #956
            vmul(view_276.ptr(), view_277.ptr(), view_278.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #956
            SetMaskNorm();  // #956
            ResetMask();  // #956
            PipeBarrier<PIPE_V>();  // #957
            const Tensor<float, Position::UB> view_279 = work;  // #958
            const Tensor<float, Position::UB> view_280 = work[64];  // #959
            SetMaskCount();  // #960
            SetVectorMask(64);  // #960
            vadd(view_268.ptr(), view_279.ptr(), view_280.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #960
            SetMaskNorm();  // #960
            ResetMask();  // #960
            PipeBarrier<PIPE_V>();  // #961
            const Tensor<float, Position::UB> view_281 = work[128];  // #962
            SetMaskCount();  // #963
            SetVectorMask(64);  // #963
            vadd(view_268.ptr(), view_268.ptr(), view_281.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #963
            SetMaskNorm();  // #963
            ResetMask();  // #963
            PipeBarrier<PIPE_V>();  // #964
            if (has_cube_5) {  // #987
                const Tensor<float, Position::UB> view_282 = cube_z[(ray * 64)];  // #965
                const Tensor<float, Position::UB> view_283 = material[384];  // #966
                const Tensor<float, Position::UB> view_284 = work;  // #967
                const Tensor<float, Position::UB> view_285 = weights;  // #968
                const Tensor<float, Position::UB> view_286 = material[384];  // #969
                SetMaskCount();  // #970
                SetVectorMask(64);  // #970
                vmul(view_284.ptr(), view_285.ptr(), view_286.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #970
                SetMaskNorm();  // #970
                ResetMask();  // #970
                const Tensor<float, Position::UB> view_287 = work[64];  // #971
                const Tensor<float, Position::UB> view_288 = weights[64];  // #972
                const Tensor<float, Position::UB> view_289 = material[448];  // #973
                PipeBarrier<PIPE_V>();  // c220: V-V hazard #974
                SetMaskCount();  // #974
                SetVectorMask(64);  // #974
                vmul(view_287.ptr(), view_288.ptr(), view_289.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #974
                SetMaskNorm();  // #974
                ResetMask();  // #974
                const Tensor<float, Position::UB> view_290 = work[128];  // #975
                const Tensor<float, Position::UB> view_291 = weights[128];  // #976
                const Tensor<float, Position::UB> view_292 = material[512];  // #977
                PipeBarrier<PIPE_V>();  // c220: V-V hazard #978
                SetMaskCount();  // #978
                SetVectorMask(64);  // #978
                vmul(view_290.ptr(), view_291.ptr(), view_292.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #978
                SetMaskNorm();  // #978
                ResetMask();  // #978
                PipeBarrier<PIPE_V>();  // #979
                const Tensor<float, Position::UB> view_293 = work;  // #980
                const Tensor<float, Position::UB> view_294 = work[64];  // #981
                SetMaskCount();  // #982
                SetVectorMask(64);  // #982
                vadd(view_282.ptr(), view_293.ptr(), view_294.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #982
                SetMaskNorm();  // #982
                ResetMask();  // #982
                PipeBarrier<PIPE_V>();  // #983
                const Tensor<float, Position::UB> view_295 = work[128];  // #984
                SetMaskCount();  // #985
                SetVectorMask(64);  // #985
                vadd(view_282.ptr(), view_282.ptr(), view_295.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #985
                SetMaskNorm();  // #985
                ResetMask();  // #985
                PipeBarrier<PIPE_V>();  // #986
            }
        }
        if (has_cube_5) {  // #1272
            PipeBarrier<PIPE_ALL>();  // #990
            SetMaskCount();  // #991
            SetVectorMask(576);  // #991
            vector_dup(cube_ratios.ptr(), (float)(1.0f), (uint8_t)(9), (uint16_t)1, 1, (uint8_t)8, 0);  // #991
            SetMaskNorm();  // #991
            ResetMask();  // #991
            PipeBarrier<PIPE_ALL>();  // #992
            for (int32_t lane_4 = 0; lane_4 < 64; lane_4 += 1) {  // #1519
                if (integers.load(lane_4 + 128) != 0LL) {  // #994 #995 #996 #1192
                    const float load_24 = floats.load(lane_4 + 256);  // #998 #999
                    const float load_25 = floats.load(lane_4 + 320);  // #1001 #1002
                    const float load_26 = cube_z.load(lane_4);  // #1004
                    const float abs_ = ((load_24) < 0 ? -(load_24) : (load_24));  // #1005
                    const float abs_1 = ((load_25) < 0 ? -(load_25) : (load_25));  // #1006
                    const float abs_2 = ((load_26) < 0 ? -(load_26) : (load_26));  // #1007
                    const int32_t face_1 = 4 + (int32_t)(load_26 < 0.0f);  // #1009 #1010 #1011
                    const bool cmp_23 = abs_ >= abs_1;  // #1012
                    bool choice_9_state = false;  // #1423
                    if (cmp_23) {  // #1016
                        choice_9_state = abs_ >= abs_2;  // #1013 #1424
                    } else {
                        choice_9_state = false;  // #1425
                    }
                    const bool choice_9 = (bool)(choice_9_state);  // #1426
                    int32_t face_5_state = 0;  // #1427
                    if (choice_9) {  // #1029
                        face_5_state = (int32_t)(load_24 < 0.0f);  // #1017 #1018 #1428
                    } else {
                        const bool cmp_26 = abs_1 >= abs_2;  // #1019
                        int32_t face_4_state = 0;  // #1429
                        if (cmp_26) {  // #1026
                            face_4_state = 2 + (int32_t)(load_25 < 0.0f);  // #1021 #1022 #1023 #1430
                        } else {
                            face_4_state = face_1;  // #1431
                        }
                        face_5_state = (int32_t)(face_4_state);  // #1432 #1433
                    }
                    const int32_t face_5 = (int32_t)(face_5_state);  // #1434
                    const int32_t load_27 = tex_id.load(lane_4);  // #1031
                    const int64_t slot = slots.load((load_27 * 6) + face_5);  // #1033 #1034 #1035
                    integers.store(lane_4, (int64_t)(slot));  // #1037
                    const float x = floats.load(lane_4 + 256);  // #1039 #1040
                    const float y = floats.load(lane_4 + 320);  // #1042 #1043
                    const float load_28 = cube_z.load(lane_4);  // #1045
                    const bool cmp_28 = face_5 == 0;  // #1046
                    float u_4_state = 0.0f;  // #1435
                    if (cmp_28) {  // #1059
                        u_4_state = -(load_28);  // #1047 #1436
                    } else {
                        const bool cmp_29 = face_5 == 1;  // #1048
                        float u_3_state = 0.0f;  // #1437
                        if (cmp_29) {  // #1056
                            u_3_state = load_28;  // #1438
                        } else {
                            const bool cmp_30 = face_5 == 5;  // #1049
                            float u_2_state = 0.0f;  // #1439
                            if (cmp_30) {  // #1053
                                u_2_state = -(x);  // #1050 #1440
                            } else {
                                u_2_state = x;  // #1441
                            }
                            u_3_state = (float)(u_2_state);  // #1442 #1443
                        }
                        u_4_state = (float)(u_3_state);  // #1444 #1445
                    }
                    const float u_4 = (float)(u_4_state);  // #1446
                    const float v = -(y);  // #1060
                    const bool cmp_31 = face_5 == 2;  // #1061
                    float v_3_state = 0.0f;  // #1447
                    if (cmp_31) {  // #1069
                        v_3_state = load_28;  // #1448
                    } else {
                        const bool cmp_32 = face_5 == 3;  // #1062
                        float v_2_state = 0.0f;  // #1449
                        if (cmp_32) {  // #1066
                            v_2_state = -(load_28);  // #1063 #1450
                        } else {
                            v_2_state = v;  // #1451
                        }
                        v_3_state = (float)(v_2_state);  // #1452 #1453
                    }
                    const float v_3 = (float)(v_3_state);  // #1454
                    const bool cmp_33 = face_5 < 2;  // #1070
                    float major_1_state = 0.0f;  // #1455
                    if (cmp_33) {  // #1077
                        major_1_state = x;  // #1456
                    } else {
                        const bool cmp_34 = face_5 < 4;  // #1071
                        float major_state = 0.0f;  // #1457
                        if (cmp_34) {  // #1074
                            major_state = y;  // #1458
                        } else {
                            major_state = load_28;  // #1459
                        }
                        major_1_state = (float)(major_state);  // #1460 #1461
                    }
                    const float major_1 = (float)(major_1_state);  // #1462
                    cube_ratios.store(lane_4, (float)(u_4));  // #1081
                    cube_ratios.store(lane_4 + 64, (float)(v_3));  // #1083 #1084
                    cube_ratios.store(lane_4 + 128, (float)(max((float)(((major_1) < 0 ? -(major_1) : (major_1))), (float)(1e-20f))));  // #1086 #1078 #1079 #1087
                    const float x_1 = floats.load(lane_4 + 384);  // #1089 #1090
                    const float y_1 = floats.load(lane_4 + 448);  // #1092 #1093
                    const float load_29 = cube_z.load(lane_4 + 64);  // #1095 #1096
                    const bool cmp_35 = face_5 == 0;  // #1097
                    float u_9_state = 0.0f;  // #1463
                    if (cmp_35) {  // #1110
                        u_9_state = -(load_29);  // #1098 #1464
                    } else {
                        const bool cmp_36 = face_5 == 1;  // #1099
                        float u_8_state = 0.0f;  // #1465
                        if (cmp_36) {  // #1107
                            u_8_state = load_29;  // #1466
                        } else {
                            const bool cmp_37 = face_5 == 5;  // #1100
                            float u_7_state = 0.0f;  // #1467
                            if (cmp_37) {  // #1104
                                u_7_state = -(x_1);  // #1101 #1468
                            } else {
                                u_7_state = x_1;  // #1469
                            }
                            u_8_state = (float)(u_7_state);  // #1470 #1471
                        }
                        u_9_state = (float)(u_8_state);  // #1472 #1473
                    }
                    const float u_9 = (float)(u_9_state);  // #1474
                    const float v_4 = -(y_1);  // #1111
                    const bool cmp_38 = face_5 == 2;  // #1112
                    float v_7_state = 0.0f;  // #1475
                    if (cmp_38) {  // #1120
                        v_7_state = load_29;  // #1476
                    } else {
                        const bool cmp_39 = face_5 == 3;  // #1113
                        float v_6_state = 0.0f;  // #1477
                        if (cmp_39) {  // #1117
                            v_6_state = -(load_29);  // #1114 #1478
                        } else {
                            v_6_state = v_4;  // #1479
                        }
                        v_7_state = (float)(v_6_state);  // #1480 #1481
                    }
                    const float v_7 = (float)(v_7_state);  // #1482
                    const bool cmp_40 = face_5 < 2;  // #1121
                    float major_3_state = 0.0f;  // #1483
                    if (cmp_40) {  // #1128
                        major_3_state = x_1;  // #1484
                    } else {
                        const bool cmp_41 = face_5 < 4;  // #1122
                        float major_2_state = 0.0f;  // #1485
                        if (cmp_41) {  // #1125
                            major_2_state = y_1;  // #1486
                        } else {
                            major_2_state = load_29;  // #1487
                        }
                        major_3_state = (float)(major_2_state);  // #1488 #1489
                    }
                    const float major_3 = (float)(major_3_state);  // #1490
                    cube_ratios.store(lane_4 + 192, (float)(u_9));  // #1132 #1133
                    cube_ratios.store(lane_4 + 256, (float)(v_7));  // #1135 #1136
                    cube_ratios.store(lane_4 + 320, (float)(max((float)(((major_3) < 0 ? -(major_3) : (major_3))), (float)(1e-20f))));  // #1138 #1129 #1130 #1139
                    const float x_2 = floats.load(lane_4 + 512);  // #1141 #1142
                    const float y_2 = floats.load(lane_4 + 576);  // #1144 #1145
                    const float load_30 = cube_z.load(lane_4 + 128);  // #1147 #1148
                    const bool cmp_42 = face_5 == 0;  // #1149
                    float u_14_state = 0.0f;  // #1491
                    if (cmp_42) {  // #1162
                        u_14_state = -(load_30);  // #1150 #1492
                    } else {
                        const bool cmp_43 = face_5 == 1;  // #1151
                        float u_13_state = 0.0f;  // #1493
                        if (cmp_43) {  // #1159
                            u_13_state = load_30;  // #1494
                        } else {
                            const bool cmp_44 = face_5 == 5;  // #1152
                            float u_12_state = 0.0f;  // #1495
                            if (cmp_44) {  // #1156
                                u_12_state = -(x_2);  // #1153 #1496
                            } else {
                                u_12_state = x_2;  // #1497
                            }
                            u_13_state = (float)(u_12_state);  // #1498 #1499
                        }
                        u_14_state = (float)(u_13_state);  // #1500 #1501
                    }
                    const float u_14 = (float)(u_14_state);  // #1502
                    const float v_8 = -(y_2);  // #1163
                    const bool cmp_45 = face_5 == 2;  // #1164
                    float v_11_state = 0.0f;  // #1503
                    if (cmp_45) {  // #1172
                        v_11_state = load_30;  // #1504
                    } else {
                        const bool cmp_46 = face_5 == 3;  // #1165
                        float v_10_state = 0.0f;  // #1505
                        if (cmp_46) {  // #1169
                            v_10_state = -(load_30);  // #1166 #1506
                        } else {
                            v_10_state = v_8;  // #1507
                        }
                        v_11_state = (float)(v_10_state);  // #1508 #1509
                    }
                    const float v_11 = (float)(v_11_state);  // #1510
                    const bool cmp_47 = face_5 < 2;  // #1173
                    float major_5_state = 0.0f;  // #1511
                    if (cmp_47) {  // #1180
                        major_5_state = x_2;  // #1512
                    } else {
                        const bool cmp_48 = face_5 < 4;  // #1174
                        float major_4_state = 0.0f;  // #1513
                        if (cmp_48) {  // #1177
                            major_4_state = y_2;  // #1514
                        } else {
                            major_4_state = load_30;  // #1515
                        }
                        major_5_state = (float)(major_4_state);  // #1516 #1517
                    }
                    const float major_5 = (float)(major_5_state);  // #1518
                    cube_ratios.store(lane_4 + 384, (float)(u_14));  // #1184 #1185
                    cube_ratios.store(lane_4 + 448, (float)(v_11));  // #1187 #1188
                    cube_ratios.store(lane_4 + 512, (float)(max((float)(((major_5) < 0 ? -(major_5) : (major_5))), (float)(1e-20f))));  // #1190 #1181 #1182 #1191
                }
            }
            PipeBarrier<PIPE_ALL>();  // #1195
            const Tensor<float, Position::UB> view_296 = cube_ratios;  // #1196
            const Tensor<float, Position::UB> view_297 = cube_ratios[64];  // #1197
            const Tensor<float, Position::UB> view_298 = cube_ratios[128];  // #1198
            SetMaskCount();  // #1199
            SetVectorMask(64);  // #1199
            vdiv(view_296.ptr(), view_296.ptr(), view_298.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #1199
            SetMaskNorm();  // #1199
            ResetMask();  // #1199
            PipeBarrier<PIPE_V>();  // c220: V-V hazard #1200
            SetMaskCount();  // #1200
            SetVectorMask(64);  // #1200
            vdiv(view_297.ptr(), view_297.ptr(), view_298.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #1200
            SetMaskNorm();  // #1200
            ResetMask();  // #1200
            PipeBarrier<PIPE_V>();  // #1201
            SetMaskCount();  // #1202
            SetVectorMask(64);  // #1202
            vadds(view_296.ptr(), view_296.ptr(), (float)(1.0f), (uint8_t)(1), (uint16_t)1, (uint16_t)1, (uint16_t)0, (uint16_t)0);  // #1202
            SetMaskNorm();  // #1202
            ResetMask();  // #1202
            PipeBarrier<PIPE_V>();  // c220: V-V hazard #1203
            SetMaskCount();  // #1203
            SetVectorMask(64);  // #1203
            vadds(view_297.ptr(), view_297.ptr(), (float)(1.0f), (uint8_t)(1), (uint16_t)1, (uint16_t)1, (uint16_t)0, (uint16_t)0);  // #1203
            SetMaskNorm();  // #1203
            ResetMask();  // #1203
            PipeBarrier<PIPE_V>();  // #1204
            SetMaskCount();  // #1205
            SetVectorMask(64);  // #1205
            vmuls(view_296.ptr(), view_296.ptr(), (float)(0.5f), (uint8_t)(1), (uint16_t)1, (uint16_t)1, (uint16_t)0, (uint16_t)0);  // #1205
            SetMaskNorm();  // #1205
            ResetMask();  // #1205
            PipeBarrier<PIPE_V>();  // c220: V-V hazard #1206
            SetMaskCount();  // #1206
            SetVectorMask(64);  // #1206
            vmuls(view_297.ptr(), view_297.ptr(), (float)(0.5f), (uint8_t)(1), (uint16_t)1, (uint16_t)1, (uint16_t)0, (uint16_t)0);  // #1206
            SetMaskNorm();  // #1206
            ResetMask();  // #1206
            const Tensor<float, Position::UB> view_299 = cube_ratios[192];  // #1207
            const Tensor<float, Position::UB> view_300 = cube_ratios[256];  // #1208
            const Tensor<float, Position::UB> view_301 = cube_ratios[320];  // #1209
            PipeBarrier<PIPE_V>();  // c220: V-V hazard #1210
            SetMaskCount();  // #1210
            SetVectorMask(64);  // #1210
            vdiv(view_299.ptr(), view_299.ptr(), view_301.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #1210
            SetMaskNorm();  // #1210
            ResetMask();  // #1210
            PipeBarrier<PIPE_V>();  // c220: V-V hazard #1211
            SetMaskCount();  // #1211
            SetVectorMask(64);  // #1211
            vdiv(view_300.ptr(), view_300.ptr(), view_301.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #1211
            SetMaskNorm();  // #1211
            ResetMask();  // #1211
            PipeBarrier<PIPE_V>();  // #1212
            SetMaskCount();  // #1213
            SetVectorMask(64);  // #1213
            vadds(view_299.ptr(), view_299.ptr(), (float)(1.0f), (uint8_t)(1), (uint16_t)1, (uint16_t)1, (uint16_t)0, (uint16_t)0);  // #1213
            SetMaskNorm();  // #1213
            ResetMask();  // #1213
            PipeBarrier<PIPE_V>();  // c220: V-V hazard #1214
            SetMaskCount();  // #1214
            SetVectorMask(64);  // #1214
            vadds(view_300.ptr(), view_300.ptr(), (float)(1.0f), (uint8_t)(1), (uint16_t)1, (uint16_t)1, (uint16_t)0, (uint16_t)0);  // #1214
            SetMaskNorm();  // #1214
            ResetMask();  // #1214
            PipeBarrier<PIPE_V>();  // #1215
            SetMaskCount();  // #1216
            SetVectorMask(64);  // #1216
            vmuls(view_299.ptr(), view_299.ptr(), (float)(0.5f), (uint8_t)(1), (uint16_t)1, (uint16_t)1, (uint16_t)0, (uint16_t)0);  // #1216
            SetMaskNorm();  // #1216
            ResetMask();  // #1216
            PipeBarrier<PIPE_V>();  // c220: V-V hazard #1217
            SetMaskCount();  // #1217
            SetVectorMask(64);  // #1217
            vmuls(view_300.ptr(), view_300.ptr(), (float)(0.5f), (uint8_t)(1), (uint16_t)1, (uint16_t)1, (uint16_t)0, (uint16_t)0);  // #1217
            SetMaskNorm();  // #1217
            ResetMask();  // #1217
            const Tensor<float, Position::UB> view_302 = cube_ratios[384];  // #1218
            const Tensor<float, Position::UB> view_303 = cube_ratios[448];  // #1219
            const Tensor<float, Position::UB> view_304 = cube_ratios[512];  // #1220
            PipeBarrier<PIPE_V>();  // c220: V-V hazard #1221
            SetMaskCount();  // #1221
            SetVectorMask(64);  // #1221
            vdiv(view_302.ptr(), view_302.ptr(), view_304.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #1221
            SetMaskNorm();  // #1221
            ResetMask();  // #1221
            PipeBarrier<PIPE_V>();  // c220: V-V hazard #1222
            SetMaskCount();  // #1222
            SetVectorMask(64);  // #1222
            vdiv(view_303.ptr(), view_303.ptr(), view_304.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #1222
            SetMaskNorm();  // #1222
            ResetMask();  // #1222
            PipeBarrier<PIPE_V>();  // #1223
            SetMaskCount();  // #1224
            SetVectorMask(64);  // #1224
            vadds(view_302.ptr(), view_302.ptr(), (float)(1.0f), (uint8_t)(1), (uint16_t)1, (uint16_t)1, (uint16_t)0, (uint16_t)0);  // #1224
            SetMaskNorm();  // #1224
            ResetMask();  // #1224
            PipeBarrier<PIPE_V>();  // c220: V-V hazard #1225
            SetMaskCount();  // #1225
            SetVectorMask(64);  // #1225
            vadds(view_303.ptr(), view_303.ptr(), (float)(1.0f), (uint8_t)(1), (uint16_t)1, (uint16_t)1, (uint16_t)0, (uint16_t)0);  // #1225
            SetMaskNorm();  // #1225
            ResetMask();  // #1225
            PipeBarrier<PIPE_V>();  // #1226
            SetMaskCount();  // #1227
            SetVectorMask(64);  // #1227
            vmuls(view_302.ptr(), view_302.ptr(), (float)(0.5f), (uint8_t)(1), (uint16_t)1, (uint16_t)1, (uint16_t)0, (uint16_t)0);  // #1227
            SetMaskNorm();  // #1227
            ResetMask();  // #1227
            PipeBarrier<PIPE_V>();  // c220: V-V hazard #1228
            SetMaskCount();  // #1228
            SetVectorMask(64);  // #1228
            vmuls(view_303.ptr(), view_303.ptr(), (float)(0.5f), (uint8_t)(1), (uint16_t)1, (uint16_t)1, (uint16_t)0, (uint16_t)0);  // #1228
            SetMaskNorm();  // #1228
            ResetMask();  // #1228
            PipeBarrier<PIPE_ALL>();  // #1229
            for (int32_t lane_5 = 0; lane_5 < 64; lane_5 += 1) {  // #1520
                if (integers.load(lane_5 + 128) != 0LL) {  // #1231 #1232 #1233 #1269
                    floats.store(lane_5 + 256, (float)(cube_ratios.load(lane_5)));  // #1237 #1235 #1238
                    floats.store(lane_5 + 320, (float)(cube_ratios.load(lane_5 + 64)));  // #1243 #1240 #1241 #1244
                    floats.store(lane_5 + 384, (float)(cube_ratios.load(lane_5 + 192)));  // #1249 #1246 #1247 #1250
                    floats.store(lane_5 + 448, (float)(cube_ratios.load(lane_5 + 256)));  // #1255 #1252 #1253 #1256
                    floats.store(lane_5 + 512, (float)(cube_ratios.load(lane_5 + 384)));  // #1261 #1258 #1259 #1262
                    floats.store(lane_5 + 576, (float)(cube_ratios.load(lane_5 + 448)));  // #1267 #1264 #1265 #1268
                }
            }
        }
        state.store(0, (int32_t)(invalid_ray_3));  // #1274
        state.store(1, (int32_t)(invalid_index_7));  // #1276
        PipeBarrier<PIPE_ALL>();  // #1277
        const GMTensor<float> view_305 = sf[((view * (13 * pitch)) + base)];  // #1280
        ub_to_gm_pad(view_305, floats, 13, 256, 0, (pitch * 4) - 256);  // #1525 #1526 #1281
        const GMTensor<int64_t> view_306 = si[((view * (5 * pitch)) + base)];  // #1284
        ub_to_gm_pad(view_306, integers, 5, 512, 0, (pitch * 8) - 512);  // #1532 #1533 #1285
        const GMTensor<int32_t> view_307 = status[((view * (blocks * 8)) + (group * 8))];  // #1288
        ub_to_gm_pad(view_307, state, 1, 32, 0, 0);  // #1289
        PipeBarrier<PIPE_ALL>();  // #1290
    }
    return;  // #1293
}
