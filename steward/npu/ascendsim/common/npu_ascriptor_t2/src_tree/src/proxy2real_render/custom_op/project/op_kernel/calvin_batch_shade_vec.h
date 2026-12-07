#pragma once
#include "tensorutils_cce.h"
using namespace ascrip;

__aicore__ inline void calvin_batch_shade_vec(GM_ADDR triangles_, GM_ADDR depth_, GM_ADDR vertices_, GM_ADDR faces_, GM_ADDR owners_, GM_ADDR uv_, GM_ADDR texture_slots_, GM_ADDR entity_rgb_, GM_ADDR cameras_, GM_ADDR far_planes_, GM_ADDR rays_, GM_ADDR light_, GM_ADDR mip_widths_, GM_ADDR mip_heights_, GM_ADDR mip_offsets_, GM_ADDR level_counts_, GM_ADDR atlas_, GM_ADDR rgb_, GM_ADDR visible_triangles_, GM_ADDR visible_depth_, GM_ADDR shade_status_, GM_ADDR sample_status_, int32_t pixels, int32_t width, int32_t pixel_pitch, int32_t vertex_count, int32_t vertex_pitch, int32_t triangle_count, int32_t entity_count, int32_t ray_count, int32_t blocks, int32_t mip_elements, int32_t slot_count, int32_t mip_stride, int64_t texture_elements, int32_t rgb_pitch, int32_t views, GM_ADDR workspace)
{
    GMTensor<int32_t> triangles((__gm__ int32_t*)triangles_);
    GMTensor<int64_t> depth((__gm__ int64_t*)depth_);
    GMTensor<float> vertices((__gm__ float*)vertices_);
    GMTensor<int64_t> faces((__gm__ int64_t*)faces_);
    GMTensor<int32_t> owners((__gm__ int32_t*)owners_);
    GMTensor<float> uv((__gm__ float*)uv_);
    GMTensor<int32_t> texture_slots((__gm__ int32_t*)texture_slots_);
    GMTensor<float> entity_rgb((__gm__ float*)entity_rgb_);
    GMTensor<float> cameras((__gm__ float*)cameras_);
    GMTensor<float> far_planes((__gm__ float*)far_planes_);
    GMTensor<float> rays((__gm__ float*)rays_);
    GMTensor<float> light((__gm__ float*)light_);
    GMTensor<int64_t> mip_widths((__gm__ int64_t*)mip_widths_);
    GMTensor<int64_t> mip_heights((__gm__ int64_t*)mip_heights_);
    GMTensor<int64_t> mip_offsets((__gm__ int64_t*)mip_offsets_);
    GMTensor<int64_t> level_counts((__gm__ int64_t*)level_counts_);
    GMTensor<float> atlas((__gm__ float*)atlas_);
    GMTensor<uint8_t> rgb((__gm__ uint8_t*)rgb_);
    GMTensor<int32_t> visible_triangles((__gm__ int32_t*)visible_triangles_);
    GMTensor<int64_t> visible_depth((__gm__ int64_t*)visible_depth_);
    GMTensor<int32_t> shade_status((__gm__ int32_t*)shade_status_);
    GMTensor<int32_t> sample_status((__gm__ int32_t*)sample_status_);
    SetAtomicNone();
    ResetMask();
    SetMaskNorm();
    const int32_t core = GetVecIdx();  // #1
    const int32_t view = ascrip::FloorMod<int32_t>(core, views);  // #2
    const int32_t idiv_1 = core / views;  // #2878
    const int32_t idiv_2 = core % views;  // #2879
    const int32_t vec_count = GetVecNum();  // #4
    const int32_t sub_1 = ((vec_count + views) - 1) - view;  // #5 #6 #7
    const int32_t idiv_9 = sub_1 / views;  // #2886
    const int32_t idiv_10 = sub_1 % views;  // #2887
    const bool idiv_11 = idiv_10 != 0;  // #2888
    const bool idiv_12 = sub_1 < 0;  // #2889
    const bool idiv_14 = idiv_12 != false;  // #2891
    const bool idiv_15 = idiv_11 && idiv_14;  // #2892
    const int32_t idiv_16 = (idiv_15) ? (1) : (0);  // #2893
    const int32_t workers = idiv_9 - idiv_16;  // #8
    const float far = far_planes.load(view * 8);  // #13 #14
    const float dx = 1.0f / cameras.load(view * 8);  // #16 #17 #18
    const float dy = 1.0f / cameras.load((view * 8) + 1);  // #20 #21 #22 #23
    const float load_2 = light.load(0);  // #25
    const float load_3 = light.load(1);  // #27
    const float load_4 = light.load(2);  // #29
    const int64_t texels = texture_elements / 3LL;  // #30
    const Tensor<int32_t, Position::UB> ids((uint64_t)(0));  // #31
    const Tensor<int64_t, Position::UB> bits((uint64_t)(256));  // #32
    const Tensor<int32_t, Position::UB> slots((uint64_t)(768));  // #33
    const Tensor<float, Position::UB> normals((uint64_t)(1024));  // #34
    const Tensor<float, Position::UB> unit((uint64_t)(1792));  // #35
    const Tensor<float, Position::UB> work((uint64_t)(2560));  // #36
    const Tensor<float, Position::UB> factors((uint64_t)(3328));  // #37
    const Tensor<float, Position::UB> coordinates((uint64_t)(3584));  // #38
    const Tensor<float, Position::UB> lod((uint64_t)(4096));  // #39
    const Tensor<float, Position::UB> colors((uint64_t)(4352));  // #40
    const Tensor<uint32_t, Position::UB> interleave((uint64_t)(5120));  // #41
    const Tensor<float, Position::UB> flat((uint64_t)(5888));  // #42
    const Tensor<int16_t, Position::UB> integers((uint64_t)(6656));  // #43
    const Tensor<half, Position::UB> half_((uint64_t)(7040));  // #44
    const Tensor<uint8_t, Position::UB> packed((uint64_t)(7424));  // #45
    const Tensor<int32_t, Position::UB> shade_flags((uint64_t)(7616));  // #46
    const Tensor<int32_t, Position::UB> sample_flags((uint64_t)(7648));  // #47
    for (int32_t lane = 0; lane < 64; lane += 1) {  // #1624
        const int32_t mul_3 = lane * 4;  // #49
        const int32_t mul_4 = lane * 3;  // #51
        interleave.store(mul_4, (uint32_t)((uint32_t)(mul_3)));  // #50 #54
        const int32_t mul_5 = mul_3 + 256;  // #56
        interleave.store(mul_4 + 1, (uint32_t)((uint32_t)(mul_5)));  // #59 #57 #61
        const int32_t mul_7 = mul_3 + 512;  // #63
        interleave.store(mul_4 + 2, (uint32_t)((uint32_t)(mul_7)));  // #66 #64 #68
    }
    SetMaskCount();  // #71
    SetVectorMask(8);  // #71
    vector_dup(shade_flags.ptr(), (int32_t)(0), (uint8_t)(1), (uint16_t)1, 1, (uint8_t)8, 0);  // #71
    SetMaskNorm();  // #71
    ResetMask();  // #71
    SetMaskCount();  // #72
    SetVectorMask(8);  // #72
    vector_dup(sample_flags.ptr(), (int32_t)(0), (uint8_t)(1), (uint16_t)1, 1, (uint8_t)8, 0);  // #72
    SetMaskNorm();  // #72
    ResetMask();  // #72
    PipeBarrier<PIPE_ALL>();  // #73
    for (int32_t group = idiv_1; ((workers) > 0 ? group < blocks : group > blocks); group += workers) {  // #2873
        const int32_t first = group * 64;  // #74
        const int32_t valid = Min(64, pixels - first);  // #75 #76
        const GMTensor<int32_t> view_2 = triangles[((view * pixel_pitch) + first)];  // #79
        gm_to_ub_pad(ids, view_2, 1, valid * 4, 0, 0);  // #2874 #80
        const GMTensor<int64_t> view_3 = depth[((view * pixel_pitch) + first)];  // #83
        gm_to_ub_pad(bits, view_3, 1, valid * 8, 0, 0);  // #2875 #84
        PipeBarrier<PIPE_V>();  // c220: V-V hazard #85
        SetMaskCount();  // #85
        SetVectorMask(64);  // #85
        vector_dup(slots.ptr(), (int32_t)(-1), (uint8_t)(1), (uint16_t)1, 1, (uint8_t)8, 0);  // #85
        SetMaskNorm();  // #85
        ResetMask();  // #85
        SetMaskCount();  // #86
        SetVectorMask(192);  // #86
        vector_dup(normals.ptr(), (float)(0.0f), (uint8_t)(3), (uint16_t)1, 1, (uint8_t)8, 0);  // #86
        SetMaskNorm();  // #86
        ResetMask();  // #86
        SetMaskCount();  // #87
        SetVectorMask(64);  // #87
        vector_dup(lod.ptr(), (float)(1.0f), (uint8_t)(1), (uint16_t)1, 1, (uint8_t)8, 0);  // #87
        SetMaskNorm();  // #87
        ResetMask();  // #87
        SetMaskCount();  // #88
        SetVectorMask(192);  // #88
        vector_dup(colors.ptr(), (float)(0.0f), (uint8_t)(3), (uint16_t)1, 1, (uint8_t)8, 0);  // #88
        SetMaskNorm();  // #88
        ResetMask();  // #88
        PipeBarrier<PIPE_ALL>();  // #89
        const Tensor<float, Position::UB> depth_1 = bits.as<float>();  // #90
        const float zero = (float)(0.0f);  // #95
        float d00_3_state = zero;  // #1625
        float d01_3_state = zero;  // #1626
        float d11_3_state = zero;  // #1627
        float den_7_state = zero;  // #1628
        float e0x_2_state = zero;  // #1629
        float e0y_2_state = zero;  // #1630
        float e0z_2_state = zero;  // #1631
        float e1x_2_state = zero;  // #1632
        float e1y_2_state = zero;  // #1633
        float e1z_2_state = zero;  // #1634
        float h_4_state = zero;  // #1635
        int32_t last_3_state = -1;  // #1636
        float nx_2_state = zero;  // #1637
        float ny_2_state = zero;  // #1638
        float nz_2_state = zero;  // #1639
        float ox_2_state = zero;  // #1640
        float oy_2_state = zero;  // #1641
        float oz_2_state = zero;  // #1642
        float plane_4_state = zero;  // #1643
        int32_t shade_error_3_state = 0;  // #1644
        int32_t slot_4_state = -1;  // #1645
        int32_t texture_error_5_state = 0;  // #1646
        bool textured_3_state = false;  // #1647
        float u0_4_state = zero;  // #1648
        float u1_4_state = zero;  // #1649
        float u2_4_state = zero;  // #1650
        float v0_4_state = zero;  // #1651
        float v1_4_state = zero;  // #1652
        float v2_4_state = zero;  // #1653
        float w_5_state = zero;  // #1654
        for (int32_t lane_1 = 0; lane_1 < valid; lane_1 += 1) {  // #2067
            const float d00_carry = (float)(d00_3_state);  // #1655
            const float d01_carry = (float)(d01_3_state);  // #1656
            const float d11_carry = (float)(d11_3_state);  // #1657
            const float den_carry = (float)(den_7_state);  // #1658
            const float e0x_carry = (float)(e0x_2_state);  // #1659
            const float e0y_carry = (float)(e0y_2_state);  // #1660
            const float e0z_carry = (float)(e0z_2_state);  // #1661
            const float e1x_carry = (float)(e1x_2_state);  // #1662
            const float e1y_carry = (float)(e1y_2_state);  // #1663
            const float e1z_carry = (float)(e1z_2_state);  // #1664
            const float h_carry = (float)(h_4_state);  // #1665
            const int32_t last_carry = (int32_t)(last_3_state);  // #1666
            const float nx_carry = (float)(nx_2_state);  // #1667
            const float ny_carry = (float)(ny_2_state);  // #1668
            const float nz_carry = (float)(nz_2_state);  // #1669
            const float ox_carry = (float)(ox_2_state);  // #1670
            const float oy_carry = (float)(oy_2_state);  // #1671
            const float oz_carry = (float)(oz_2_state);  // #1672
            const float plane_carry = (float)(plane_4_state);  // #1673
            const int32_t shade_error_carry = (int32_t)(shade_error_3_state);  // #1674
            const int32_t slot_carry = (int32_t)(slot_4_state);  // #1675
            const int32_t texture_error_carry = (int32_t)(texture_error_5_state);  // #1676
            const bool textured_carry = (bool)(textured_3_state);  // #1677
            const float u0_carry = (float)(u0_4_state);  // #1678
            const float u1_carry = (float)(u1_4_state);  // #1679
            const float u2_carry = (float)(u2_4_state);  // #1680
            const float v0_carry = (float)(v0_4_state);  // #1681
            const float v1_carry = (float)(v1_4_state);  // #1682
            const float v2_carry = (float)(v2_4_state);  // #1683
            const float w_carry = (float)(w_5_state);  // #1684
            const int32_t tid = ids.load(lane_1);  // #97
            const int32_t mul_9 = 2 * lane_1;  // #98
            const Tensor<float, Position::UB> point_10 = bits.as<float>()[mul_9];  // #99
            const float z = point_10.load(0);  // #100
            const bool cmp = tid >= 0;  // #101
            bool choice_1_state = false;  // #1685
            if (cmp) {  // #109
                const bool cmp_1 = tid < triangle_count;  // #102
                bool choice_state = false;  // #1686
                if (cmp_1) {  // #106
                    choice_state = z <= far;  // #103 #1687
                } else {
                    choice_state = false;  // #1688
                }
                choice_1_state = (bool)(choice_state);  // #1689 #1690
            } else {
                choice_1_state = false;  // #1691
            }
            const bool choice_1 = (bool)(choice_1_state);  // #1692
            float d00_2_state = 0.0f;  // #1693
            float d01_2_state = 0.0f;  // #1694
            float d11_2_state = 0.0f;  // #1695
            float den_6_state = 0.0f;  // #1696
            float e0x_1_state = 0.0f;  // #1697
            float e0y_1_state = 0.0f;  // #1698
            float e0z_1_state = 0.0f;  // #1699
            float e1x_1_state = 0.0f;  // #1700
            float e1y_1_state = 0.0f;  // #1701
            float e1z_1_state = 0.0f;  // #1702
            float h_3_state = 0.0f;  // #1703
            int32_t last_2_state = 0;  // #1704
            float nx_1_state = 0.0f;  // #1705
            float ny_1_state = 0.0f;  // #1706
            float nz_1_state = 0.0f;  // #1707
            float ox_1_state = 0.0f;  // #1708
            float oy_1_state = 0.0f;  // #1709
            float oz_1_state = 0.0f;  // #1710
            float plane_3_state = 0.0f;  // #1711
            int32_t shade_error_2_state = 0;  // #1712
            int32_t slot_3_state = 0;  // #1713
            int32_t texture_error_4_state = 0;  // #1714
            bool textured_2_state = false;  // #1715
            float u0_3_state = 0.0f;  // #1716
            float u1_3_state = 0.0f;  // #1717
            float u2_3_state = 0.0f;  // #1718
            float v0_3_state = 0.0f;  // #1719
            float v1_3_state = 0.0f;  // #1720
            float v2_3_state = 0.0f;  // #1721
            float w_4_state = 0.0f;  // #1722
            if (choice_1) {  // #515
                const bool cmp_3 = tid != last_carry;  // #110
                float d00_1_state = 0.0f;  // #1723
                float d01_1_state = 0.0f;  // #1724
                float d11_1_state = 0.0f;  // #1725
                float den_2_state = 0.0f;  // #1726
                float e0x_state = 0.0f;  // #1727
                float e0y_state = 0.0f;  // #1728
                float e0z_state = 0.0f;  // #1729
                float e1x_state = 0.0f;  // #1730
                float e1y_state = 0.0f;  // #1731
                float e1z_state = 0.0f;  // #1732
                float h_2_state = 0.0f;  // #1733
                int32_t last_1_state = 0;  // #1734
                float nx_state = 0.0f;  // #1735
                float ny_state = 0.0f;  // #1736
                float nz_state = 0.0f;  // #1737
                float ox_state = 0.0f;  // #1738
                float oy_state = 0.0f;  // #1739
                float oz_state = 0.0f;  // #1740
                float plane_2_state = 0.0f;  // #1741
                int32_t slot_2_state = 0;  // #1742
                int32_t texture_error_3_state = 0;  // #1743
                bool textured_1_state = false;  // #1744
                float u0_2_state = 0.0f;  // #1745
                float u1_2_state = 0.0f;  // #1746
                float u2_2_state = 0.0f;  // #1747
                float v0_2_state = 0.0f;  // #1748
                float v1_2_state = 0.0f;  // #1749
                float v2_2_state = 0.0f;  // #1750
                float w_2_state = 0.0f;  // #1751
                if (cmp_3) {  // #258
                    const int64_t load_5 = faces.load(tid * 3);  // #112 #113
                    const float load_6 = vertices.load((view * vertex_pitch) + (load_5 * 3LL));  // #115 #116 #117 #118
                    const float load_7 = vertices.load((view * vertex_pitch) + ((load_5 * 3LL) + 1LL));  // #120 #121 #122 #123 #124
                    const float load_8 = vertices.load((view * vertex_pitch) + ((load_5 * 3LL) + 2LL));  // #126 #127 #128 #129 #130
                    const int64_t load_9 = faces.load((tid * 3) + 1);  // #132 #133 #134
                    const float sub_5 = vertices.load((view * vertex_pitch) + (load_9 * 3LL)) - load_6;  // #136 #137 #138 #139 #152
                    const float sub_6 = vertices.load((view * vertex_pitch) + ((load_9 * 3LL) + 1LL)) - load_7;  // #141 #142 #143 #144 #145 #153
                    const float sub_7 = vertices.load((view * vertex_pitch) + ((load_9 * 3LL) + 2LL)) - load_8;  // #147 #148 #149 #150 #151 #154
                    const int64_t load_13 = faces.load((tid * 3) + 2);  // #156 #157 #158
                    const float sub_8 = vertices.load((view * vertex_pitch) + (load_13 * 3LL)) - load_6;  // #160 #161 #162 #163 #176
                    const float sub_9 = vertices.load((view * vertex_pitch) + ((load_13 * 3LL) + 1LL)) - load_7;  // #165 #166 #167 #168 #169 #177
                    const float sub_10 = vertices.load((view * vertex_pitch) + ((load_13 * 3LL) + 2LL)) - load_8;  // #171 #172 #173 #174 #175 #178
                    const float sub_11 = (sub_6 * sub_10) - (sub_7 * sub_9);  // #179 #180 #181
                    const float sub_12 = (sub_7 * sub_8) - (sub_5 * sub_10);  // #182 #183 #184
                    const float sub_13 = (sub_5 * sub_9) - (sub_6 * sub_8);  // #185 #186 #187
                    const int32_t slot_1 = texture_slots.load(tid);  // #189
                    const bool cmp_4 = 0 <= slot_1;  // #190
                    bool choice_2_state = false;  // #1752
                    if (cmp_4) {  // #194
                        choice_2_state = slot_1 < slot_count;  // #191 #1753
                    } else {
                        choice_2_state = false;  // #1754
                    }
                    const bool choice_2 = (bool)(choice_2_state);  // #1755
                    float d00_state = 0.0f;  // #1756
                    float d01_state = 0.0f;  // #1757
                    float d11_state = 0.0f;  // #1758
                    float den_1_state = 0.0f;  // #1759
                    float h_1_state = 0.0f;  // #1760
                    float plane_1_state = 0.0f;  // #1761
                    int32_t texture_error_2_state = 0;  // #1762
                    bool textured_state = false;  // #1763
                    float u0_1_state = 0.0f;  // #1764
                    float u1_1_state = 0.0f;  // #1765
                    float u2_1_state = 0.0f;  // #1766
                    float v0_1_state = 0.0f;  // #1767
                    float v1_1_state = 0.0f;  // #1768
                    float v2_1_state = 0.0f;  // #1769
                    float w_1_state = 0.0f;  // #1770
                    if (choice_2) {  // #255
                        const float add_28 = ((sub_5 * sub_5) + (sub_6 * sub_6)) + (sub_7 * sub_7);  // #195 #196 #197 #198 #199
                        const float add_30 = ((sub_5 * sub_8) + (sub_6 * sub_9)) + (sub_7 * sub_10);  // #200 #201 #202 #203 #204
                        const float add_32 = ((sub_8 * sub_8) + (sub_9 * sub_9)) + (sub_10 * sub_10);  // #205 #206 #207 #208 #209
                        const float den = (add_28 * add_32) - (add_30 * add_30);  // #210 #211 #212
                        const float plane = ((sub_11 * load_6) + (sub_12 * load_7)) + (sub_13 * load_8);  // #213 #214 #215 #216 #217
                        const float u0 = uv.load(tid * 6);  // #219 #220
                        const float v0 = uv.load((tid * 6) + 1);  // #222 #223 #224
                        const float u1 = uv.load((tid * 6) + 2);  // #226 #227 #228
                        const float v1 = uv.load((tid * 6) + 3);  // #230 #231 #232
                        const float u2 = uv.load((tid * 6) + 4);  // #234 #235 #236
                        const float v2 = uv.load((tid * 6) + 5);  // #238 #239 #240
                        const float w = (float)(mip_widths.load(slot_1 * mip_stride));  // #241 #243 #244
                        const float h = (float)(mip_heights.load(slot_1 * mip_stride));  // #245 #247 #248
                        d00_state = add_28;  // #1771
                        d01_state = add_30;  // #1772
                        d11_state = add_32;  // #1773
                        den_1_state = den;  // #1774
                        h_1_state = h;  // #1775
                        plane_1_state = plane;  // #1776
                        texture_error_2_state = texture_error_carry;  // #1777
                        textured_state = true;  // #1778
                        u0_1_state = u0;  // #1779
                        u1_1_state = u1;  // #1780
                        u2_1_state = u2;  // #1781
                        v0_1_state = v0;  // #1782
                        v1_1_state = v1;  // #1783
                        v2_1_state = v2;  // #1784
                        w_1_state = w;  // #1785
                    } else {
                        const bool cmp_6 = slot_1 != -1;  // #249
                        int32_t texture_error_1_state = 0;  // #1786
                        if (cmp_6) {  // #252
                            texture_error_1_state = 1;  // #1787
                        } else {
                            texture_error_1_state = texture_error_carry;  // #1788
                        }
                        const int32_t texture_error_1 = (int32_t)(texture_error_1_state);  // #1789
                        d00_state = d00_carry;  // #1790
                        d01_state = d01_carry;  // #1791
                        d11_state = d11_carry;  // #1792
                        den_1_state = den_carry;  // #1793
                        h_1_state = h_carry;  // #1794
                        plane_1_state = plane_carry;  // #1795
                        texture_error_2_state = texture_error_1;  // #1796
                        textured_state = textured_carry;  // #1797
                        u0_1_state = u0_carry;  // #1798
                        u1_1_state = u1_carry;  // #1799
                        u2_1_state = u2_carry;  // #1800
                        v0_1_state = v0_carry;  // #1801
                        v1_1_state = v1_carry;  // #1802
                        v2_1_state = v2_carry;  // #1803
                        w_1_state = w_carry;  // #1804
                    }
                    const float d00 = (float)(d00_state);  // #1805
                    const float d01 = (float)(d01_state);  // #1806
                    const float d11 = (float)(d11_state);  // #1807
                    const float den_1 = (float)(den_1_state);  // #1808
                    const float h_1 = (float)(h_1_state);  // #1809
                    const float plane_1 = (float)(plane_1_state);  // #1810
                    const int32_t texture_error_2 = (int32_t)(texture_error_2_state);  // #1811
                    const bool textured = (bool)(textured_state);  // #1812
                    const float u0_1 = (float)(u0_1_state);  // #1813
                    const float u1_1 = (float)(u1_1_state);  // #1814
                    const float u2_1 = (float)(u2_1_state);  // #1815
                    const float v0_1 = (float)(v0_1_state);  // #1816
                    const float v1_1 = (float)(v1_1_state);  // #1817
                    const float v2_1 = (float)(v2_1_state);  // #1818
                    const float w_1 = (float)(w_1_state);  // #1819
                    d00_1_state = d00;  // #1820
                    d01_1_state = d01;  // #1821
                    d11_1_state = d11;  // #1822
                    den_2_state = den_1;  // #1823
                    e0x_state = sub_5;  // #1824
                    e0y_state = sub_6;  // #1825
                    e0z_state = sub_7;  // #1826
                    e1x_state = sub_8;  // #1827
                    e1y_state = sub_9;  // #1828
                    e1z_state = sub_10;  // #1829
                    h_2_state = h_1;  // #1830
                    last_1_state = tid;  // #1831
                    nx_state = sub_11;  // #1832
                    ny_state = sub_12;  // #1833
                    nz_state = sub_13;  // #1834
                    ox_state = load_6;  // #1835
                    oy_state = load_7;  // #1836
                    oz_state = load_8;  // #1837
                    plane_2_state = plane_1;  // #1838
                    slot_2_state = slot_1;  // #1839
                    texture_error_3_state = texture_error_2;  // #1840
                    textured_1_state = textured;  // #1841
                    u0_2_state = u0_1;  // #1842
                    u1_2_state = u1_1;  // #1843
                    u2_2_state = u2_1;  // #1844
                    v0_2_state = v0_1;  // #1845
                    v1_2_state = v1_1;  // #1846
                    v2_2_state = v2_1;  // #1847
                    w_2_state = w_1;  // #1848
                } else {
                    d00_1_state = d00_carry;  // #1849
                    d01_1_state = d01_carry;  // #1850
                    d11_1_state = d11_carry;  // #1851
                    den_2_state = den_carry;  // #1852
                    e0x_state = e0x_carry;  // #1853
                    e0y_state = e0y_carry;  // #1854
                    e0z_state = e0z_carry;  // #1855
                    e1x_state = e1x_carry;  // #1856
                    e1y_state = e1y_carry;  // #1857
                    e1z_state = e1z_carry;  // #1858
                    h_2_state = h_carry;  // #1859
                    last_1_state = last_carry;  // #1860
                    nx_state = nx_carry;  // #1861
                    ny_state = ny_carry;  // #1862
                    nz_state = nz_carry;  // #1863
                    ox_state = ox_carry;  // #1864
                    oy_state = oy_carry;  // #1865
                    oz_state = oz_carry;  // #1866
                    plane_2_state = plane_carry;  // #1867
                    slot_2_state = slot_carry;  // #1868
                    texture_error_3_state = texture_error_carry;  // #1869
                    textured_1_state = textured_carry;  // #1870
                    u0_2_state = u0_carry;  // #1871
                    u1_2_state = u1_carry;  // #1872
                    u2_2_state = u2_carry;  // #1873
                    v0_2_state = v0_carry;  // #1874
                    v1_2_state = v1_carry;  // #1875
                    v2_2_state = v2_carry;  // #1876
                    w_2_state = w_carry;  // #1877
                }
                const float d00_1 = (float)(d00_1_state);  // #1878
                const float d01_1 = (float)(d01_1_state);  // #1879
                const float d11_1 = (float)(d11_1_state);  // #1880
                const float den_2 = (float)(den_2_state);  // #1881
                const float e0x = (float)(e0x_state);  // #1882
                const float e0y = (float)(e0y_state);  // #1883
                const float e0z = (float)(e0z_state);  // #1884
                const float e1x = (float)(e1x_state);  // #1885
                const float e1y = (float)(e1y_state);  // #1886
                const float e1z = (float)(e1z_state);  // #1887
                const float h_2 = (float)(h_2_state);  // #1888
                const int32_t last_1 = (int32_t)(last_1_state);  // #1889
                const float nx = (float)(nx_state);  // #1890
                const float ny = (float)(ny_state);  // #1891
                const float nz = (float)(nz_state);  // #1892
                const float ox = (float)(ox_state);  // #1893
                const float oy = (float)(oy_state);  // #1894
                const float oz = (float)(oz_state);  // #1895
                const float plane_2 = (float)(plane_2_state);  // #1896
                const int32_t slot_2 = (int32_t)(slot_2_state);  // #1897
                const int32_t texture_error_3 = (int32_t)(texture_error_3_state);  // #1898
                const bool textured_1 = (bool)(textured_1_state);  // #1899
                const float u0_2 = (float)(u0_2_state);  // #1900
                const float u1_2 = (float)(u1_2_state);  // #1901
                const float u2_2 = (float)(u2_2_state);  // #1902
                const float v0_2 = (float)(v0_2_state);  // #1903
                const float v1_2 = (float)(v1_2_state);  // #1904
                const float v2_2 = (float)(v2_2_state);  // #1905
                const float w_2 = (float)(w_2_state);  // #1906
                normals.store(lane_1, (float)(nx));  // #260
                normals.store(64 + lane_1, (float)(ny));  // #262 #263
                normals.store(128 + lane_1, (float)(nz));  // #265 #266
                const bool cmp_7 = 0 <= slot_2;  // #267
                bool choice_3_state = false;  // #1907
                if (cmp_7) {  // #271
                    choice_3_state = slot_2 < slot_count;  // #268 #1908
                } else {
                    choice_3_state = false;  // #1909
                }
                const bool choice_3 = (bool)(choice_3_state);  // #1910
                if (choice_3) {  // #494
                    const int32_t pixel = first + lane_1;  // #272
                    const int32_t mod = ascrip::FloorMod<int32_t>(pixel, width);  // #273
                    const float x = rays.load((view * ray_count) + mod);  // #275 #276 #277
                    const int32_t idiv_17 = pixel / width;  // #2894
                    const int32_t idiv_18 = pixel % width;  // #2895
                    const bool idiv_19 = idiv_18 != 0;  // #2896
                    const bool idiv_20 = pixel < 0;  // #2897
                    const bool idiv_21 = width < 0;  // #2898
                    const bool idiv_22 = idiv_20 != idiv_21;  // #2899
                    const bool idiv_23 = idiv_19 && idiv_22;  // #2900
                    const int32_t idiv_24 = (idiv_23) ? (1) : (0);  // #2901
                    const int32_t div = idiv_17 - idiv_24;  // #279
                    const int32_t add_43 = (width + 1) + div;  // #278 #280
                    const float y = rays.load((view * ray_count) + add_43);  // #282 #283 #284
                    const float cast_3 = (float)(0.3333333333333333f);  // #285
                    const float cast_4 = (float)(0.3333333333333333f);  // #286
                    const float footprint = (float)(0.0f);  // #287
                    const bool cmp_9 = den_2 > 1e-30f;  // #288
                    float b_state = 0.0f;  // #1911
                    float c_state = 0.0f;  // #1912
                    float footprint_2_state = 0.0f;  // #1913
                    if (cmp_9) {  // #470
                        const float sub_14 = (x * z) - ox;  // #289 #290
                        const float sub_15 = (y * z) - oy;  // #291 #292
                        const float sub_16 = z - oz;  // #293
                        const float add_46 = ((sub_14 * e0x) + (sub_15 * e0y)) + (sub_16 * e0z);  // #294 #295 #296 #297 #298
                        const float add_48 = ((sub_14 * e1x) + (sub_15 * e1y)) + (sub_16 * e1z);  // #299 #300 #301 #302 #303
                        const float min_ = min((float)(max((float)(((d11_1 * add_46) - (d01_1 * add_48)) / den_2), (float)(0.0f))), (float)(1.0f));  // #304 #305 #306 #307 #312 #313
                        const float min_1 = min((float)(max((float)(((d00_1 * add_48) - (d01_1 * add_46)) / den_2), (float)(0.0f))), (float)(1.0f));  // #308 #309 #310 #311 #314 #315
                        const float den_3 = ((nx * x) + (ny * y)) + nz;  // #316 #317 #318 #319
                        const bool cmp_10 = ((den_3) < 0 ? -(den_3) : (den_3)) > 1e-30f;  // #320 #321
                        float safe_state = 0.0f;  // #1914
                        if (cmp_10) {  // #324
                            safe_state = den_3;  // #1915
                        } else {
                            safe_state = 1e-30f;  // #1916
                        }
                        const float safe = (float)(safe_state);  // #1917
                        const float div_3 = plane_2 / safe;  // #325
                        const float sub_19 = (x * div_3) - ox;  // #326 #327
                        const float sub_20 = (y * div_3) - oy;  // #328 #329
                        const float sub_21 = div_3 - oz;  // #330
                        const float add_51 = ((sub_19 * e0x) + (sub_20 * e0y)) + (sub_21 * e0z);  // #331 #332 #333 #334 #335
                        const float add_53 = ((sub_19 * e1x) + (sub_20 * e1y)) + (sub_21 * e1z);  // #336 #337 #338 #339 #340
                        const float div_4 = ((d11_1 * add_51) - (d01_1 * add_53)) / den_2;  // #341 #342 #343 #344
                        const float div_5 = ((d00_1 * add_53) - (d01_1 * add_51)) / den_2;  // #345 #346 #347 #348
                        const float sub_25 = (1.0f - div_4) - div_5;  // #349 #350
                        const float add_55 = ((sub_25 * u0_2) + (div_4 * u1_2)) + (div_5 * u2_2);  // #351 #352 #353 #354 #355
                        const float add_57 = ((sub_25 * v0_2) + (div_4 * v1_2)) + (div_5 * v2_2);  // #356 #357 #358 #359 #360
                        const float add_58 = x + dx;  // #361
                        const float den_4 = ((nx * add_58) + (ny * y)) + nz;  // #362 #363 #364 #365
                        const bool cmp_11 = ((den_4) < 0 ? -(den_4) : (den_4)) > 1e-30f;  // #366 #367
                        float safe_1_state = 0.0f;  // #1918
                        if (cmp_11) {  // #370
                            safe_1_state = den_4;  // #1919
                        } else {
                            safe_1_state = 1e-30f;  // #1920
                        }
                        const float safe_1 = (float)(safe_1_state);  // #1921
                        const float div_6 = plane_2 / safe_1;  // #371
                        const float sub_26 = (add_58 * div_6) - ox;  // #372 #373
                        const float sub_27 = (y * div_6) - oy;  // #374 #375
                        const float sub_28 = div_6 - oz;  // #376
                        const float add_61 = ((sub_26 * e0x) + (sub_27 * e0y)) + (sub_28 * e0z);  // #377 #378 #379 #380 #381
                        const float add_63 = ((sub_26 * e1x) + (sub_27 * e1y)) + (sub_28 * e1z);  // #382 #383 #384 #385 #386
                        const float div_7 = ((d11_1 * add_61) - (d01_1 * add_63)) / den_2;  // #387 #388 #389 #390
                        const float div_8 = ((d00_1 * add_63) - (d01_1 * add_61)) / den_2;  // #391 #392 #393 #394
                        const float sub_32 = (1.0f - div_7) - div_8;  // #395 #396
                        const float add_65 = ((sub_32 * u0_2) + (div_7 * u1_2)) + (div_8 * u2_2);  // #397 #398 #399 #400 #401
                        const float add_67 = ((sub_32 * v0_2) + (div_7 * v1_2)) + (div_8 * v2_2);  // #402 #403 #404 #405 #406
                        const float add_68 = y + dy;  // #407
                        const float den_5 = ((nx * x) + (ny * add_68)) + nz;  // #408 #409 #410 #411
                        const bool cmp_12 = ((den_5) < 0 ? -(den_5) : (den_5)) > 1e-30f;  // #412 #413
                        float safe_2_state = 0.0f;  // #1922
                        if (cmp_12) {  // #416
                            safe_2_state = den_5;  // #1923
                        } else {
                            safe_2_state = 1e-30f;  // #1924
                        }
                        const float safe_2 = (float)(safe_2_state);  // #1925
                        const float div_9 = plane_2 / safe_2;  // #417
                        const float sub_33 = (x * div_9) - ox;  // #418 #419
                        const float sub_34 = (add_68 * div_9) - oy;  // #420 #421
                        const float sub_35 = div_9 - oz;  // #422
                        const float add_71 = ((sub_33 * e0x) + (sub_34 * e0y)) + (sub_35 * e0z);  // #423 #424 #425 #426 #427
                        const float add_73 = ((sub_33 * e1x) + (sub_34 * e1y)) + (sub_35 * e1z);  // #428 #429 #430 #431 #432
                        const float div_10 = ((d11_1 * add_71) - (d01_1 * add_73)) / den_2;  // #433 #434 #435 #436
                        const float div_11 = ((d00_1 * add_73) - (d01_1 * add_71)) / den_2;  // #437 #438 #439 #440
                        const float sub_39 = (1.0f - div_10) - div_11;  // #441 #442
                        const float footprint_1 = max((float)((((add_65 - add_55) * w_2) * ((add_65 - add_55) * w_2)) + (((add_67 - add_57) * h_2) * ((add_67 - add_57) * h_2))), (float)(((((((sub_39 * u0_2) + (div_10 * u1_2)) + (div_11 * u2_2)) - add_55) * w_2) * (((((sub_39 * u0_2) + (div_10 * u1_2)) + (div_11 * u2_2)) - add_55) * w_2)) + ((((((sub_39 * v0_2) + (div_10 * v1_2)) + (div_11 * v2_2)) - add_57) * h_2) * (((((sub_39 * v0_2) + (div_10 * v1_2)) + (div_11 * v2_2)) - add_57) * h_2))));  // #453 #454 #461 #455 #456 #462 #463 #443 #444 #445 #446 #447 #457 #458 #464 #448 #449 #450 #451 #452 #459 #460 #465 #466 #467
                        b_state = min_;  // #1926
                        c_state = min_1;  // #1927
                        footprint_2_state = footprint_1;  // #1928
                    } else {
                        b_state = cast_3;  // #1929
                        c_state = cast_4;  // #1930
                        footprint_2_state = footprint;  // #1931
                    }
                    const float b = (float)(b_state);  // #1932
                    const float c = (float)(c_state);  // #1933
                    const float footprint_2 = (float)(footprint_2_state);  // #1934
                    const float w_3 = min((float)(max((float)((1.0f - b) - c), (float)(0.0f))), (float)(1.0f));  // #471 #472 #473 #474
                    coordinates.store(lane_1, (float)(((w_3 * u0_2) + (b * u1_2)) + (c * u2_2)));  // #475 #476 #477 #478 #479 #486
                    coordinates.store(64 + lane_1, (float)(((w_3 * v0_2) + (b * v1_2)) + (c * v2_2)));  // #488 #480 #481 #482 #483 #484 #489
                    lod.store(lane_1, (float)(footprint_2));  // #491
                    slots.store(lane_1, (int32_t)(slot_2));  // #493
                }
                d00_2_state = d00_1;  // #1935
                d01_2_state = d01_1;  // #1936
                d11_2_state = d11_1;  // #1937
                den_6_state = den_2;  // #1938
                e0x_1_state = e0x;  // #1939
                e0y_1_state = e0y;  // #1940
                e0z_1_state = e0z;  // #1941
                e1x_1_state = e1x;  // #1942
                e1y_1_state = e1y;  // #1943
                e1z_1_state = e1z;  // #1944
                h_3_state = h_2;  // #1945
                last_2_state = last_1;  // #1946
                nx_1_state = nx;  // #1947
                ny_1_state = ny;  // #1948
                nz_1_state = nz;  // #1949
                ox_1_state = ox;  // #1950
                oy_1_state = oy;  // #1951
                oz_1_state = oz;  // #1952
                plane_3_state = plane_2;  // #1953
                shade_error_2_state = shade_error_carry;  // #1954
                slot_3_state = slot_2;  // #1955
                texture_error_4_state = texture_error_3;  // #1956
                textured_2_state = textured_1;  // #1957
                u0_3_state = u0_2;  // #1958
                u1_3_state = u1_2;  // #1959
                u2_3_state = u2_2;  // #1960
                v0_3_state = v0_2;  // #1961
                v1_3_state = v1_2;  // #1962
                v2_3_state = v2_2;  // #1963
                w_4_state = w_2;  // #1964
            } else {
                const bool cmp_13 = tid != 2147483647;  // #495
                bool choice_5_state = false;  // #1965
                if (cmp_13) {  // #503
                    const bool cmp_14 = tid < 0;  // #496
                    bool choice_4_state = false;  // #1966
                    if (cmp_14) {  // #500
                        choice_4_state = true;  // #1967
                    } else {
                        choice_4_state = tid >= triangle_count;  // #497 #1968
                    }
                    choice_5_state = (bool)(choice_4_state);  // #1969 #1970
                } else {
                    choice_5_state = false;  // #1971
                }
                const bool choice_5 = (bool)(choice_5_state);  // #1972
                int32_t shade_error_1_state = 0;  // #1973
                if (choice_5) {  // #506
                    shade_error_1_state = 1;  // #1974
                } else {
                    shade_error_1_state = shade_error_carry;  // #1975
                }
                const int32_t shade_error_1 = (int32_t)(shade_error_1_state);  // #1976
                ids.store(lane_1, (int32_t)(2147483647));  // #509
                bits.store(lane_1, (int64_t)(2139095040LL));  // #512
                d00_2_state = d00_carry;  // #1977
                d01_2_state = d01_carry;  // #1978
                d11_2_state = d11_carry;  // #1979
                den_6_state = den_carry;  // #1980
                e0x_1_state = e0x_carry;  // #1981
                e0y_1_state = e0y_carry;  // #1982
                e0z_1_state = e0z_carry;  // #1983
                e1x_1_state = e1x_carry;  // #1984
                e1y_1_state = e1y_carry;  // #1985
                e1z_1_state = e1z_carry;  // #1986
                h_3_state = h_carry;  // #1987
                last_2_state = last_carry;  // #1988
                nx_1_state = nx_carry;  // #1989
                ny_1_state = ny_carry;  // #1990
                nz_1_state = nz_carry;  // #1991
                ox_1_state = ox_carry;  // #1992
                oy_1_state = oy_carry;  // #1993
                oz_1_state = oz_carry;  // #1994
                plane_3_state = plane_carry;  // #1995
                shade_error_2_state = shade_error_1;  // #1996
                slot_3_state = slot_carry;  // #1997
                texture_error_4_state = texture_error_carry;  // #1998
                textured_2_state = textured_carry;  // #1999
                u0_3_state = u0_carry;  // #2000
                u1_3_state = u1_carry;  // #2001
                u2_3_state = u2_carry;  // #2002
                v0_3_state = v0_carry;  // #2003
                v1_3_state = v1_carry;  // #2004
                v2_3_state = v2_carry;  // #2005
                w_4_state = w_carry;  // #2006
            }
            const float d00_2 = (float)(d00_2_state);  // #2007
            const float d01_2 = (float)(d01_2_state);  // #2008
            const float d11_2 = (float)(d11_2_state);  // #2009
            const float den_6 = (float)(den_6_state);  // #2010
            const float e0x_1 = (float)(e0x_1_state);  // #2011
            const float e0y_1 = (float)(e0y_1_state);  // #2012
            const float e0z_1 = (float)(e0z_1_state);  // #2013
            const float e1x_1 = (float)(e1x_1_state);  // #2014
            const float e1y_1 = (float)(e1y_1_state);  // #2015
            const float e1z_1 = (float)(e1z_1_state);  // #2016
            const float h_3 = (float)(h_3_state);  // #2017
            const int32_t last_2 = (int32_t)(last_2_state);  // #2018
            const float nx_1 = (float)(nx_1_state);  // #2019
            const float ny_1 = (float)(ny_1_state);  // #2020
            const float nz_1 = (float)(nz_1_state);  // #2021
            const float ox_1 = (float)(ox_1_state);  // #2022
            const float oy_1 = (float)(oy_1_state);  // #2023
            const float oz_1 = (float)(oz_1_state);  // #2024
            const float plane_3 = (float)(plane_3_state);  // #2025
            const int32_t shade_error_2 = (int32_t)(shade_error_2_state);  // #2026
            const int32_t slot_3 = (int32_t)(slot_3_state);  // #2027
            const int32_t texture_error_4 = (int32_t)(texture_error_4_state);  // #2028
            const bool textured_2 = (bool)(textured_2_state);  // #2029
            const float u0_3 = (float)(u0_3_state);  // #2030
            const float u1_3 = (float)(u1_3_state);  // #2031
            const float u2_3 = (float)(u2_3_state);  // #2032
            const float v0_3 = (float)(v0_3_state);  // #2033
            const float v1_3 = (float)(v1_3_state);  // #2034
            const float v2_3 = (float)(v2_3_state);  // #2035
            const float w_4 = (float)(w_4_state);  // #2036
            d00_3_state = d00_2;  // #2037
            d01_3_state = d01_2;  // #2038
            d11_3_state = d11_2;  // #2039
            den_7_state = den_6;  // #2040
            e0x_2_state = e0x_1;  // #2041
            e0y_2_state = e0y_1;  // #2042
            e0z_2_state = e0z_1;  // #2043
            e1x_2_state = e1x_1;  // #2044
            e1y_2_state = e1y_1;  // #2045
            e1z_2_state = e1z_1;  // #2046
            h_4_state = h_3;  // #2047
            last_3_state = last_2;  // #2048
            nx_2_state = nx_1;  // #2049
            ny_2_state = ny_1;  // #2050
            nz_2_state = nz_1;  // #2051
            ox_2_state = ox_1;  // #2052
            oy_2_state = oy_1;  // #2053
            oz_2_state = oz_1;  // #2054
            plane_4_state = plane_3;  // #2055
            shade_error_3_state = shade_error_2;  // #2056
            slot_4_state = slot_3;  // #2057
            texture_error_5_state = texture_error_4;  // #2058
            textured_3_state = textured_2;  // #2059
            u0_4_state = u0_3;  // #2060
            u1_4_state = u1_3;  // #2061
            u2_4_state = u2_3;  // #2062
            v0_4_state = v0_3;  // #2063
            v1_4_state = v1_3;  // #2064
            v2_4_state = v2_3;  // #2065
            w_5_state = w_4;  // #2066
        }
        const int32_t shade_error_3 = (int32_t)(shade_error_3_state);  // #2068
        const int32_t texture_error_5 = (int32_t)(texture_error_5_state);  // #2069
        const bool textured_3 = (bool)(textured_3_state);  // #2070
        PipeBarrier<PIPE_ALL>();  // #518
        if (textured_3) {  // #528
            SetMaskCount();  // #519
            SetVectorMask(64);  // #519
            vsqrt(lod.ptr(), lod.ptr(), (uint8_t)(1), (uint16_t)1, (uint16_t)1, (uint8_t)0, (uint8_t)0);  // #519
            SetMaskNorm();  // #519
            ResetMask();  // #519
            PipeBarrier<PIPE_V>();  // #520
            SetMaskCount();  // #521
            SetVectorMask(64);  // #521
            vmaxs(lod.ptr(), lod.ptr(), (float)(1e-08f), (uint8_t)(1), (uint16_t)1, (uint16_t)1, (uint8_t)0, (uint8_t)0, false, false);  // #521
            SetMaskNorm();  // #521
            ResetMask();  // #521
            PipeBarrier<PIPE_V>();  // #522
            SetMaskCount();  // #523
            SetVectorMask(64);  // #523
            vln(lod.ptr(), lod.ptr(), (uint8_t)(1), (uint16_t)1, (uint16_t)1, (uint8_t)0, (uint8_t)0);  // #523
            SetMaskNorm();  // #523
            ResetMask();  // #523
            PipeBarrier<PIPE_V>();  // #524
            SetMaskCount();  // #525
            SetVectorMask(64);  // #525
            vmuls(lod.ptr(), lod.ptr(), (float)(1.4426950408889634f), (uint8_t)(1), (uint16_t)1, (uint16_t)1, (uint16_t)0, (uint16_t)0);  // #525
            SetMaskNorm();  // #525
            ResetMask();  // #525
            PipeBarrier<PIPE_V>();  // #526
            SetMaskCount();  // #527
            SetVectorMask(64);  // #527
            vmaxs(lod.ptr(), lod.ptr(), (float)(0.0f), (uint8_t)(1), (uint16_t)1, (uint16_t)1, (uint8_t)0, (uint8_t)0, false, false);  // #527
            SetMaskNorm();  // #527
            ResetMask();  // #527
        }
        const Tensor<float, Position::UB> view_4 = work;  // #529
        const Tensor<float, Position::UB> view_5 = normals;  // #530
        const Tensor<float, Position::UB> view_6 = normals;  // #531
        SetMaskCount();  // #532
        SetVectorMask(64);  // #532
        vmul(view_4.ptr(), view_5.ptr(), view_6.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #532
        SetMaskNorm();  // #532
        ResetMask();  // #532
        const Tensor<float, Position::UB> view_7 = work[64];  // #533
        const Tensor<float, Position::UB> view_8 = normals[64];  // #534
        const Tensor<float, Position::UB> view_9 = normals[64];  // #535
        PipeBarrier<PIPE_V>();  // c220: V-V hazard #536
        SetMaskCount();  // #536
        SetVectorMask(64);  // #536
        vmul(view_7.ptr(), view_8.ptr(), view_9.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #536
        SetMaskNorm();  // #536
        ResetMask();  // #536
        const Tensor<float, Position::UB> view_10 = work[128];  // #537
        const Tensor<float, Position::UB> view_11 = normals[128];  // #538
        const Tensor<float, Position::UB> view_12 = normals[128];  // #539
        PipeBarrier<PIPE_V>();  // c220: V-V hazard #540
        SetMaskCount();  // #540
        SetVectorMask(64);  // #540
        vmul(view_10.ptr(), view_11.ptr(), view_12.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #540
        SetMaskNorm();  // #540
        ResetMask();  // #540
        PipeBarrier<PIPE_V>();  // #541
        const Tensor<float, Position::UB> view_13 = work;  // #542
        const Tensor<float, Position::UB> view_14 = work[64];  // #543
        SetMaskCount();  // #544
        SetVectorMask(64);  // #544
        vadd(factors.ptr(), view_13.ptr(), view_14.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #544
        SetMaskNorm();  // #544
        ResetMask();  // #544
        PipeBarrier<PIPE_V>();  // #545
        const Tensor<float, Position::UB> view_15 = work[128];  // #546
        SetMaskCount();  // #547
        SetVectorMask(64);  // #547
        vadd(factors.ptr(), factors.ptr(), view_15.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #547
        SetMaskNorm();  // #547
        ResetMask();  // #547
        PipeBarrier<PIPE_V>();  // #548
        SetMaskCount();  // #549
        SetVectorMask(64);  // #549
        vsqrt(factors.ptr(), factors.ptr(), (uint8_t)(1), (uint16_t)1, (uint16_t)1, (uint8_t)0, (uint8_t)0);  // #549
        SetMaskNorm();  // #549
        ResetMask();  // #549
        PipeBarrier<PIPE_V>();  // #550
        SetMaskCount();  // #551
        SetVectorMask(64);  // #551
        vmaxs(factors.ptr(), factors.ptr(), (float)(1e-12f), (uint8_t)(1), (uint16_t)1, (uint16_t)1, (uint8_t)0, (uint8_t)0, false, false);  // #551
        SetMaskNorm();  // #551
        ResetMask();  // #551
        PipeBarrier<PIPE_V>();  // #552
        const Tensor<float, Position::UB> view_16 = unit;  // #553
        const Tensor<float, Position::UB> view_17 = normals;  // #554
        SetMaskCount();  // #555
        SetVectorMask(64);  // #555
        vdiv(view_16.ptr(), view_17.ptr(), factors.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #555
        SetMaskNorm();  // #555
        ResetMask();  // #555
        const Tensor<float, Position::UB> view_18 = unit[64];  // #556
        const Tensor<float, Position::UB> view_19 = normals[64];  // #557
        PipeBarrier<PIPE_V>();  // c220: V-V hazard #558
        SetMaskCount();  // #558
        SetVectorMask(64);  // #558
        vdiv(view_18.ptr(), view_19.ptr(), factors.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #558
        SetMaskNorm();  // #558
        ResetMask();  // #558
        const Tensor<float, Position::UB> view_20 = unit[128];  // #559
        const Tensor<float, Position::UB> view_21 = normals[128];  // #560
        PipeBarrier<PIPE_V>();  // c220: V-V hazard #561
        SetMaskCount();  // #561
        SetVectorMask(64);  // #561
        vdiv(view_20.ptr(), view_21.ptr(), factors.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #561
        SetMaskNorm();  // #561
        ResetMask();  // #561
        PipeBarrier<PIPE_V>();  // #562
        const Tensor<float, Position::UB> view_22 = work;  // #563
        const Tensor<float, Position::UB> view_23 = unit;  // #564
        SetMaskCount();  // #565
        SetVectorMask(64);  // #565
        vmuls(view_22.ptr(), view_23.ptr(), (float)(load_2), (uint8_t)(1), (uint16_t)1, (uint16_t)1, (uint16_t)0, (uint16_t)0);  // #565
        SetMaskNorm();  // #565
        ResetMask();  // #565
        const Tensor<float, Position::UB> view_24 = work[64];  // #566
        const Tensor<float, Position::UB> view_25 = unit[64];  // #567
        PipeBarrier<PIPE_V>();  // c220: V-V hazard #568
        SetMaskCount();  // #568
        SetVectorMask(64);  // #568
        vmuls(view_24.ptr(), view_25.ptr(), (float)(load_3), (uint8_t)(1), (uint16_t)1, (uint16_t)1, (uint16_t)0, (uint16_t)0);  // #568
        SetMaskNorm();  // #568
        ResetMask();  // #568
        const Tensor<float, Position::UB> view_26 = work[128];  // #569
        const Tensor<float, Position::UB> view_27 = unit[128];  // #570
        PipeBarrier<PIPE_V>();  // c220: V-V hazard #571
        SetMaskCount();  // #571
        SetVectorMask(64);  // #571
        vmuls(view_26.ptr(), view_27.ptr(), (float)(load_4), (uint8_t)(1), (uint16_t)1, (uint16_t)1, (uint16_t)0, (uint16_t)0);  // #571
        SetMaskNorm();  // #571
        ResetMask();  // #571
        PipeBarrier<PIPE_V>();  // #572
        const Tensor<float, Position::UB> view_28 = work;  // #573
        const Tensor<float, Position::UB> view_29 = work[64];  // #574
        SetMaskCount();  // #575
        SetVectorMask(64);  // #575
        vadd(factors.ptr(), view_28.ptr(), view_29.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #575
        SetMaskNorm();  // #575
        ResetMask();  // #575
        PipeBarrier<PIPE_V>();  // #576
        const Tensor<float, Position::UB> view_30 = work[128];  // #577
        SetMaskCount();  // #578
        SetVectorMask(64);  // #578
        vadd(factors.ptr(), factors.ptr(), view_30.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #578
        SetMaskNorm();  // #578
        ResetMask();  // #578
        PipeBarrier<PIPE_V>();  // #579
        SetMaskCount();  // #580
        SetVectorMask(64);  // #580
        vabs(factors.ptr(), factors.ptr(), (uint8_t)(1), (uint16_t)1, (uint16_t)1, (uint8_t)0, (uint8_t)0);  // #580
        SetMaskNorm();  // #580
        ResetMask();  // #580
        PipeBarrier<PIPE_V>();  // #581
        SetMaskCount();  // #582
        SetVectorMask(64);  // #582
        vmuls(factors.ptr(), factors.ptr(), (float)(0.7f), (uint8_t)(1), (uint16_t)1, (uint16_t)1, (uint16_t)0, (uint16_t)0);  // #582
        SetMaskNorm();  // #582
        ResetMask();  // #582
        PipeBarrier<PIPE_V>();  // #583
        SetMaskCount();  // #584
        SetVectorMask(64);  // #584
        vadds(factors.ptr(), factors.ptr(), (float)(0.3f), (uint8_t)(1), (uint16_t)1, (uint16_t)1, (uint16_t)0, (uint16_t)0);  // #584
        SetMaskNorm();  // #584
        ResetMask();  // #584
        PipeBarrier<PIPE_V>();  // #585
        PipeBarrier<PIPE_ALL>();  // #586
        const float cast_19 = (float)(0.0f);  // #601
        const float cast_20 = (float)(0.0f);  // #602
        float base_b_4_state = (float)(0.0f);  // #603 #2071
        float base_g_4_state = cast_20;  // #2072
        float base_r_4_state = cast_19;  // #2073
        int64_t hh_7_state = 0LL;  // #2074
        int64_t high_key_6_state = -1LL;  // #2075
        int64_t ho_7_state = 0LL;  // #2076
        int64_t hw_7_state = 0LL;  // #2077
        int32_t last_8_state = -1;  // #2078
        int64_t lh_5_state = 0LL;  // #2079
        int64_t lo_5_state = 0LL;  // #2080
        int64_t low_key_4_state = -1LL;  // #2081
        int64_t lw_5_state = 0LL;  // #2082
        int32_t owner_3_state = -1;  // #2083
        int32_t shade_error_7_state = 0;  // #2084
        int32_t slot_9_state = -1;  // #2085
        int32_t texture_error_13_state = 0;  // #2086
        int64_t top_6_state = 0LL;  // #2087
        for (int32_t lane_2 = 0; lane_2 < valid; lane_2 += 1) {  // #2870
            const float base_b_carry = (float)(base_b_4_state);  // #2088
            const float base_g_carry = (float)(base_g_4_state);  // #2089
            const float base_r_carry = (float)(base_r_4_state);  // #2090
            const int64_t hh_carry = (int64_t)(hh_7_state);  // #2091
            const int64_t high_key_carry = (int64_t)(high_key_6_state);  // #2092
            const int64_t ho_carry = (int64_t)(ho_7_state);  // #2093
            const int64_t hw_carry = (int64_t)(hw_7_state);  // #2094
            const int32_t last_carry_1 = (int32_t)(last_8_state);  // #2095
            const int64_t lh_carry = (int64_t)(lh_5_state);  // #2096
            const int64_t lo_carry = (int64_t)(lo_5_state);  // #2097
            const int64_t low_key_carry = (int64_t)(low_key_4_state);  // #2098
            const int64_t lw_carry = (int64_t)(lw_5_state);  // #2099
            const int32_t owner_carry = (int32_t)(owner_3_state);  // #2100
            const int32_t shade_error_carry_1 = (int32_t)(shade_error_7_state);  // #2101
            const int32_t slot_carry_1 = (int32_t)(slot_9_state);  // #2102
            const int32_t texture_error_carry_1 = (int32_t)(texture_error_13_state);  // #2103
            const int64_t top_carry = (int64_t)(top_6_state);  // #2104
            const int32_t tid_1 = ids.load(lane_2);  // #605
            const bool cmp_16 = tid_1 != 2147483647;  // #606
            float base_b_3_state = 0.0f;  // #2105
            float base_g_3_state = 0.0f;  // #2106
            float base_r_3_state = 0.0f;  // #2107
            int64_t hh_6_state = 0LL;  // #2108
            int64_t high_key_5_state = 0LL;  // #2109
            int64_t ho_6_state = 0LL;  // #2110
            int64_t hw_6_state = 0LL;  // #2111
            int32_t last_7_state = 0;  // #2112
            int64_t lh_4_state = 0LL;  // #2113
            int64_t lo_4_state = 0LL;  // #2114
            int64_t low_key_3_state = 0LL;  // #2115
            int64_t lw_4_state = 0LL;  // #2116
            int32_t owner_2_state = 0;  // #2117
            int32_t shade_error_6_state = 0;  // #2118
            int32_t slot_8_state = 0;  // #2119
            int32_t texture_error_12_state = 0;  // #2120
            int64_t top_5_state = 0LL;  // #2121
            if (cmp_16) {  // #1568
                const bool cmp_17 = tid_1 != last_carry_1;  // #607
                float base_b_2_state = 0.0f;  // #2122
                float base_g_2_state = 0.0f;  // #2123
                float base_r_2_state = 0.0f;  // #2124
                int32_t last_4_state = 0;  // #2125
                int32_t owner_1_state = 0;  // #2126
                int32_t shade_error_5_state = 0;  // #2127
                int32_t slot_7_state = 0;  // #2128
                int64_t top_4_state = 0LL;  // #2129
                if (cmp_17) {  // #640
                    const int32_t owner = owners.load(tid_1);  // #609
                    const bool cmp_18 = owner < 0;  // #610
                    bool choice_6_state = false;  // #2130
                    if (cmp_18) {  // #614
                        choice_6_state = true;  // #2131
                    } else {
                        choice_6_state = owner >= entity_count;  // #611 #2132
                    }
                    const bool choice_6 = (bool)(choice_6_state);  // #2133
                    float base_b_1_state = 0.0f;  // #2134
                    float base_g_1_state = 0.0f;  // #2135
                    float base_r_1_state = 0.0f;  // #2136
                    int32_t shade_error_4_state = 0;  // #2137
                    int32_t slot_6_state = 0;  // #2138
                    int64_t top_3_state = 0LL;  // #2139
                    if (choice_6) {  // #637
                        base_b_1_state = base_b_carry;  // #2140
                        base_g_1_state = base_g_carry;  // #2141
                        base_r_1_state = base_r_carry;  // #2142
                        shade_error_4_state = 1;  // #2143
                        slot_6_state = slot_carry_1;  // #2144
                        top_3_state = top_carry;  // #2145
                    } else {
                        const float base_r = entity_rgb.load(owner * 3);  // #616 #617
                        const float base_g = entity_rgb.load((owner * 3) + 1);  // #619 #620 #621
                        const float base_b = entity_rgb.load((owner * 3) + 2);  // #623 #624 #625
                        const int32_t slot_5 = slots.load(lane_2);  // #627
                        const bool cmp_20 = slot_5 >= 0;  // #628
                        int64_t top_2_state = 0LL;  // #2146
                        if (cmp_20) {  // #634
                            top_2_state = level_counts.load(slot_5) - 1LL;  // #630 #631 #2147
                        } else {
                            top_2_state = top_carry;  // #2148
                        }
                        const int64_t top_2 = (int64_t)(top_2_state);  // #2149
                        base_b_1_state = base_b;  // #2150
                        base_g_1_state = base_g;  // #2151
                        base_r_1_state = base_r;  // #2152
                        shade_error_4_state = shade_error_carry_1;  // #2153
                        slot_6_state = slot_5;  // #2154
                        top_3_state = top_2;  // #2155
                    }
                    const float base_b_1 = (float)(base_b_1_state);  // #2156
                    const float base_g_1 = (float)(base_g_1_state);  // #2157
                    const float base_r_1 = (float)(base_r_1_state);  // #2158
                    const int32_t shade_error_4 = (int32_t)(shade_error_4_state);  // #2159
                    const int32_t slot_6 = (int32_t)(slot_6_state);  // #2160
                    const int64_t top_3 = (int64_t)(top_3_state);  // #2161
                    base_b_2_state = base_b_1;  // #2162
                    base_g_2_state = base_g_1;  // #2163
                    base_r_2_state = base_r_1;  // #2164
                    last_4_state = tid_1;  // #2165
                    owner_1_state = owner;  // #2166
                    shade_error_5_state = shade_error_4;  // #2167
                    slot_7_state = slot_6;  // #2168
                    top_4_state = top_3;  // #2169
                } else {
                    base_b_2_state = base_b_carry;  // #2170
                    base_g_2_state = base_g_carry;  // #2171
                    base_r_2_state = base_r_carry;  // #2172
                    last_4_state = last_carry_1;  // #2173
                    owner_1_state = owner_carry;  // #2174
                    shade_error_5_state = shade_error_carry_1;  // #2175
                    slot_7_state = slot_carry_1;  // #2176
                    top_4_state = top_carry;  // #2177
                }
                const float base_b_2 = (float)(base_b_2_state);  // #2178
                const float base_g_2 = (float)(base_g_2_state);  // #2179
                const float base_r_2 = (float)(base_r_2_state);  // #2180
                const int32_t last_4 = (int32_t)(last_4_state);  // #2181
                const int32_t owner_1 = (int32_t)(owner_1_state);  // #2182
                const int32_t shade_error_5 = (int32_t)(shade_error_5_state);  // #2183
                const int32_t slot_7 = (int32_t)(slot_7_state);  // #2184
                const int64_t top_4 = (int64_t)(top_4_state);  // #2185
                const bool cmp_21 = 0 <= owner_1;  // #641
                bool choice_7_state = false;  // #2186
                if (cmp_21) {  // #645
                    choice_7_state = owner_1 < entity_count;  // #642 #2187
                } else {
                    choice_7_state = false;  // #2188
                }
                const bool choice_7 = (bool)(choice_7_state);  // #2189
                int64_t hh_5_state = 0LL;  // #2190
                int64_t high_key_4_state = 0LL;  // #2191
                int64_t ho_5_state = 0LL;  // #2192
                int64_t hw_5_state = 0LL;  // #2193
                int64_t lh_3_state = 0LL;  // #2194
                int64_t lo_3_state = 0LL;  // #2195
                int64_t low_key_2_state = 0LL;  // #2196
                int64_t lw_3_state = 0LL;  // #2197
                int32_t texture_error_11_state = 0;  // #2198
                if (choice_7) {  // #1565
                    const float cast_22 = (float)(1.0f);  // #646
                    const float cast_23 = (float)(1.0f);  // #647
                    const float cast_24 = (float)(1.0f);  // #648
                    const bool cmp_23 = slot_7 >= 0;  // #649
                    float b_2_state = 0.0f;  // #2199
                    float g_1_state = 0.0f;  // #2200
                    int64_t hh_4_state = 0LL;  // #2201
                    int64_t high_key_3_state = 0LL;  // #2202
                    int64_t ho_4_state = 0LL;  // #2203
                    int64_t hw_4_state = 0LL;  // #2204
                    int64_t lh_2_state = 0LL;  // #2205
                    int64_t lo_2_state = 0LL;  // #2206
                    int64_t low_key_1_state = 0LL;  // #2207
                    int64_t lw_2_state = 0LL;  // #2208
                    float r_1_state = 0.0f;  // #2209
                    int32_t texture_error_10_state = 0;  // #2210
                    if (cmp_23) {  // #1551
                        const float level = lod.load(lane_2);  // #651
                        const int64_t low = Min((int64_t)(level), top_4);  // #652 #653
                        const int64_t high = Min(low + 1LL, top_4);  // #654 #655
                        const float blend = min((float)(max((float)(level - (float)(low)), (float)(0.0f))), (float)(1.0f));  // #656 #657 #658 #659
                        const float load_20 = coordinates.load(lane_2);  // #661
                        const float residual = load_20 - load_20;  // #662
                        const bool cmp_24 = load_20 > -8388608.0f;  // #663
                        bool choice_8_state = false;  // #2211
                        if (cmp_24) {  // #667
                            choice_8_state = load_20 < 8388608.0f;  // #664 #2212
                        } else {
                            choice_8_state = false;  // #2213
                        }
                        const bool choice_8 = (bool)(choice_8_state);  // #2214
                        float u_state = 0.0f;  // #2215
                        if (choice_8) {  // #679
                            const int32_t i = (int32_t)(load_20);  // #668
                            const bool cmp_26 = (float)(i) > load_20;  // #669 #670
                            int32_t i_2_state = 0;  // #2216
                            if (cmp_26) {  // #674
                                i_2_state = i - 1;  // #671 #2217
                            } else {
                                i_2_state = i;  // #2218
                            }
                            const int32_t i_2 = (int32_t)(i_2_state);  // #2219
                            u_state = load_20 - (float)(i_2);  // #675 #676 #2220
                        } else {
                            u_state = residual;  // #2221
                        }
                        const float u = (float)(u_state);  // #2222
                        const float load_21 = coordinates.load(64 + lane_2);  // #681 #682
                        const float residual_2 = load_21 - load_21;  // #683
                        const bool cmp_27 = load_21 > -8388608.0f;  // #684
                        bool choice_9_state = false;  // #2223
                        if (cmp_27) {  // #688
                            choice_9_state = load_21 < 8388608.0f;  // #685 #2224
                        } else {
                            choice_9_state = false;  // #2225
                        }
                        const bool choice_9 = (bool)(choice_9_state);  // #2226
                        float residual_4_state = 0.0f;  // #2227
                        if (choice_9) {  // #700
                            const int32_t i_3 = (int32_t)(load_21);  // #689
                            const bool cmp_29 = (float)(i_3) > load_21;  // #690 #691
                            int32_t i_5_state = 0;  // #2228
                            if (cmp_29) {  // #695
                                i_5_state = i_3 - 1;  // #692 #2229
                            } else {
                                i_5_state = i_3;  // #2230
                            }
                            const int32_t i_5 = (int32_t)(i_5_state);  // #2231
                            residual_4_state = load_21 - (float)(i_5);  // #696 #697 #2232
                        } else {
                            residual_4_state = residual_2;  // #2233
                        }
                        const float residual_4 = (float)(residual_4_state);  // #2234
                        const float v = 1.0f - residual_4;  // #701
                        const int32_t start = slot_7 * mip_stride;  // #702
                        const int64_t index = start + low;  // #703
                        const bool cmp_30 = index != low_key_carry;  // #704
                        int64_t lh_1_state = 0LL;  // #2235
                        int64_t lo_1_state = 0LL;  // #2236
                        int64_t low_key_state = 0LL;  // #2237
                        int64_t lw_1_state = 0LL;  // #2238
                        if (cmp_30) {  // #713
                            const int64_t lw = mip_widths.load(index);  // #706
                            const int64_t lh = mip_heights.load(index);  // #708
                            const int64_t lo = mip_offsets.load(index);  // #710
                            lh_1_state = lh;  // #2239
                            lo_1_state = lo;  // #2240
                            low_key_state = index;  // #2241
                            lw_1_state = lw;  // #2242
                        } else {
                            lh_1_state = lh_carry;  // #2243
                            lo_1_state = lo_carry;  // #2244
                            low_key_state = low_key_carry;  // #2245
                            lw_1_state = lw_carry;  // #2246
                        }
                        const int64_t lh_1 = (int64_t)(lh_1_state);  // #2247
                        const int64_t lo_1 = (int64_t)(lo_1_state);  // #2248
                        const int64_t low_key = (int64_t)(low_key_state);  // #2249
                        const int64_t lw_1 = (int64_t)(lw_1_state);  // #2250
                        const float cast_31 = (float)(0.0f);  // #714
                        const float cast_32 = (float)(0.0f);  // #715
                        const float cast_33 = (float)(0.0f);  // #716
                        const bool cmp_31 = lw_1 > 0LL;  // #718
                        bool choice_15_state = false;  // #2251
                        if (cmp_31) {  // #744
                            const bool cmp_32 = lh_1 > 0LL;  // #719
                            bool choice_14_state = false;  // #2252
                            if (cmp_32) {  // #741
                                const bool cmp_33 = lw_1 < 8388608LL;  // #720
                                bool choice_13_state = false;  // #2253
                                if (cmp_33) {  // #738
                                    const bool cmp_34 = lh_1 < 8388608LL;  // #721
                                    bool choice_12_state = false;  // #2254
                                    if (cmp_34) {  // #735
                                        const bool cmp_35 = lo_1 >= 0LL;  // #722
                                        bool choice_11_state = false;  // #2255
                                        if (cmp_35) {  // #732
                                            const bool cmp_36 = (lo_1 + (lw_1 * lh_1)) <= texels;  // #723 #724 #725
                                            bool choice_10_state = false;  // #2256
                                            if (cmp_36) {  // #729
                                                choice_10_state = texels <= 715827882LL;  // #726 #2257
                                            } else {
                                                choice_10_state = false;  // #2258
                                            }
                                            choice_11_state = (bool)(choice_10_state);  // #2259 #2260
                                        } else {
                                            choice_11_state = false;  // #2261
                                        }
                                        choice_12_state = (bool)(choice_11_state);  // #2262 #2263
                                    } else {
                                        choice_12_state = false;  // #2264
                                    }
                                    choice_13_state = (bool)(choice_12_state);  // #2265 #2266
                                } else {
                                    choice_13_state = false;  // #2267
                                }
                                choice_14_state = (bool)(choice_13_state);  // #2268 #2269
                            } else {
                                choice_14_state = false;  // #2270
                            }
                            choice_15_state = (bool)(choice_14_state);  // #2271 #2272
                        } else {
                            choice_15_state = false;  // #2273
                        }
                        const bool choice_15 = (bool)(choice_15_state);  // #2274
                        float blue_6_state = 0.0f;  // #2275
                        int32_t error_2_state = 0;  // #2276
                        float green_6_state = 0.0f;  // #2277
                        float red_6_state = 0.0f;  // #2278
                        if (choice_15) {  // #1114
                            const bool cmp_38 = u >= 0.0f;  // #745
                            bool choice_18_state = false;  // #2279
                            if (cmp_38) {  // #757
                                const bool cmp_39 = u <= 1.0f;  // #746
                                bool choice_17_state = false;  // #2280
                                if (cmp_39) {  // #754
                                    const bool cmp_40 = v >= 0.0f;  // #747
                                    bool choice_16_state = false;  // #2281
                                    if (cmp_40) {  // #751
                                        choice_16_state = v <= 1.0f;  // #748 #2282
                                    } else {
                                        choice_16_state = false;  // #2283
                                    }
                                    choice_17_state = (bool)(choice_16_state);  // #2284 #2285
                                } else {
                                    choice_17_state = false;  // #2286
                                }
                                choice_18_state = (bool)(choice_17_state);  // #2287 #2288
                            } else {
                                choice_18_state = false;  // #2289
                            }
                            const bool choice_18 = (bool)(choice_18_state);  // #2290
                            float blue_1_state = 0.0f;  // #2291
                            int32_t error_1_state = 0;  // #2292
                            float green_1_state = 0.0f;  // #2293
                            float red_1_state = 0.0f;  // #2294
                            if (choice_18) {  // #888
                                const int32_t w_6 = (int32_t)(lw_1);  // #758
                                const int32_t h_5 = (int32_t)(lh_1);  // #759
                                const float x_1 = (u * (float)(w_6)) - 0.5f;  // #760 #761 #762
                                const float y_1 = (v * (float)(h_5)) - 0.5f;  // #763 #764 #765
                                const bool cmp_42 = x_1 >= 0.0f;  // #766
                                int32_t x0_state = 0;  // #2295
                                if (cmp_42) {  // #770
                                    x0_state = (int32_t)(x_1);  // #767 #2296
                                } else {
                                    x0_state = -1;  // #2297
                                }
                                const int32_t x0 = (int32_t)(x0_state);  // #2298
                                const bool cmp_43 = y_1 >= 0.0f;  // #771
                                int32_t y0_state = 0;  // #2299
                                if (cmp_43) {  // #775
                                    y0_state = (int32_t)(y_1);  // #772 #2300
                                } else {
                                    y0_state = -1;  // #2301
                                }
                                const int32_t y0_ = (int32_t)(y0_state);  // #2302
                                const int32_t x1 = x0 + 1;  // #776
                                const int32_t y1_ = y0_ + 1;  // #777
                                const float ax = x_1 - (float)(x0);  // #778 #779
                                const float ay = y_1 - (float)(y0_);  // #780 #781
                                const bool cmp_44 = x0 >= 0;  // #782
                                int32_t lx_state = 0;  // #2303
                                if (cmp_44) {  // #786
                                    lx_state = x0;  // #2304
                                } else {
                                    lx_state = w_6 - 1;  // #783 #2305
                                }
                                const int32_t lx = (int32_t)(lx_state);  // #2306
                                const bool cmp_45 = x1 < w_6;  // #787
                                int32_t rx_state = 0;  // #2307
                                if (cmp_45) {  // #790
                                    rx_state = x1;  // #2308
                                } else {
                                    rx_state = 0;  // #2309
                                }
                                const int32_t rx = (int32_t)(rx_state);  // #2310
                                const bool cmp_46 = y0_ >= 0;  // #791
                                int32_t ly_state = 0;  // #2311
                                if (cmp_46) {  // #795
                                    ly_state = y0_;  // #2312
                                } else {
                                    ly_state = h_5 - 1;  // #792 #2313
                                }
                                const int32_t ly = (int32_t)(ly_state);  // #2314
                                const bool cmp_47 = y1_ < h_5;  // #796
                                int32_t ry_state = 0;  // #2315
                                if (cmp_47) {  // #799
                                    ry_state = y1_;  // #2316
                                } else {
                                    ry_state = 0;  // #2317
                                }
                                const int32_t ry = (int32_t)(ry_state);  // #2318
                                const int32_t cast_40 = (int32_t)(lo_1);  // #800
                                const int32_t row0 = cast_40 + (ly * w_6);  // #801 #802
                                const int32_t row1 = cast_40 + (ry * w_6);  // #804 #805
                                const int32_t i00 = 3 * (row0 + lx);  // #806 #807
                                const int32_t i01 = 3 * (row0 + rx);  // #808 #809
                                const int32_t i10 = 3 * (row1 + lx);  // #810 #811
                                const int32_t i11 = 3 * (row1 + rx);  // #812 #813
                                const float p00 = atlas.load(i00);  // #816
                                const float p01 = atlas.load(i01);  // #819
                                const float p10 = atlas.load(i10);  // #822
                                const float p11 = atlas.load(i11);  // #825
                                const float red = (((p00 * (1.0f - ax)) + (p01 * ax)) * (1.0f - ay)) + (((p10 * (1.0f - ax)) + (p11 * ax)) * ay);  // #826 #827 #828 #829 #830 #831 #832 #833 #834 #835 #836 #837
                                const float p00_1 = atlas.load(i00 + 1);  // #838 #840
                                const float p01_1 = atlas.load(i01 + 1);  // #841 #843
                                const float p10_1 = atlas.load(i10 + 1);  // #844 #846
                                const float p11_1 = atlas.load(i11 + 1);  // #847 #849
                                const float green = (((p00_1 * (1.0f - ax)) + (p01_1 * ax)) * (1.0f - ay)) + (((p10_1 * (1.0f - ax)) + (p11_1 * ax)) * ay);  // #850 #851 #852 #853 #854 #855 #856 #857 #858 #859 #860 #861
                                const float p00_2 = atlas.load(i00 + 2);  // #862 #864
                                const float p01_2 = atlas.load(i01 + 2);  // #865 #867
                                const float p10_2 = atlas.load(i10 + 2);  // #868 #870
                                const float p11_2 = atlas.load(i11 + 2);  // #871 #873
                                blue_1_state = (((p00_2 * (1.0f - ax)) + (p01_2 * ax)) * (1.0f - ay)) + (((p10_2 * (1.0f - ax)) + (p11_2 * ax)) * ay);  // #874 #875 #876 #877 #878 #879 #880 #881 #882 #883 #884 #885 #2319
                                error_1_state = 0;  // #2320
                                green_1_state = green;  // #2321
                                red_1_state = red;  // #2322
                            } else {
                                blue_1_state = cast_33;  // #2323
                                error_1_state = 1;  // #2324
                                green_1_state = cast_32;  // #2325
                                red_1_state = cast_31;  // #2326
                            }
                            const float blue_1 = (float)(blue_1_state);  // #2327
                            const int32_t error_1 = (int32_t)(error_1_state);  // #2328
                            const float green_1 = (float)(green_1_state);  // #2329
                            const float red_1 = (float)(red_1_state);  // #2330
                            blue_6_state = blue_1;  // #2331
                            error_2_state = error_1;  // #2332
                            green_6_state = green_1;  // #2333
                            red_6_state = red_1;  // #2334
                        } else {
                            const float red_2 = (float)(0.0f);  // #889
                            const float green_2 = (float)(0.0f);  // #890
                            const float blue_2 = (float)(0.0f);  // #891
                            const bool cmp_48 = u >= 0.0f;  // #892
                            bool choice_28_state = false;  // #2335
                            if (cmp_48) {  // #933
                                const bool cmp_49 = u <= 1.0f;  // #893
                                bool choice_27_state = false;  // #2336
                                if (cmp_49) {  // #930
                                    const bool cmp_50 = v >= 0.0f;  // #894
                                    bool choice_26_state = false;  // #2337
                                    if (cmp_50) {  // #927
                                        const bool cmp_51 = v <= 1.0f;  // #895
                                        bool choice_25_state = false;  // #2338
                                        if (cmp_51) {  // #924
                                            const bool cmp_52 = lw_1 > 0LL;  // #896
                                            bool choice_24_state = false;  // #2339
                                            if (cmp_52) {  // #921
                                                const bool cmp_53 = lh_1 > 0LL;  // #897
                                                bool choice_23_state = false;  // #2340
                                                if (cmp_53) {  // #918
                                                    const bool cmp_54 = lw_1 < 2147483648LL;  // #898
                                                    bool choice_22_state = false;  // #2341
                                                    if (cmp_54) {  // #915
                                                        const bool cmp_55 = lh_1 < 2147483648LL;  // #899
                                                        bool choice_21_state = false;  // #2342
                                                        if (cmp_55) {  // #912
                                                            const bool cmp_56 = (lw_1 * lh_1) < 2147483648LL;  // #900 #901
                                                            bool choice_20_state = false;  // #2343
                                                            if (cmp_56) {  // #909
                                                                const bool cmp_57 = lo_1 >= 0LL;  // #902
                                                                bool choice_19_state = false;  // #2344
                                                                if (cmp_57) {  // #906
                                                                    choice_19_state = lo_1 < texels;  // #903 #2345
                                                                } else {
                                                                    choice_19_state = false;  // #2346
                                                                }
                                                                choice_20_state = (bool)(choice_19_state);  // #2347 #2348
                                                            } else {
                                                                choice_20_state = false;  // #2349
                                                            }
                                                            choice_21_state = (bool)(choice_20_state);  // #2350 #2351
                                                        } else {
                                                            choice_21_state = false;  // #2352
                                                        }
                                                        choice_22_state = (bool)(choice_21_state);  // #2353 #2354
                                                    } else {
                                                        choice_22_state = false;  // #2355
                                                    }
                                                    choice_23_state = (bool)(choice_22_state);  // #2356 #2357
                                                } else {
                                                    choice_23_state = false;  // #2358
                                                }
                                                choice_24_state = (bool)(choice_23_state);  // #2359 #2360
                                            } else {
                                                choice_24_state = false;  // #2361
                                            }
                                            choice_25_state = (bool)(choice_24_state);  // #2362 #2363
                                        } else {
                                            choice_25_state = false;  // #2364
                                        }
                                        choice_26_state = (bool)(choice_25_state);  // #2365 #2366
                                    } else {
                                        choice_26_state = false;  // #2367
                                    }
                                    choice_27_state = (bool)(choice_26_state);  // #2368 #2369
                                } else {
                                    choice_27_state = false;  // #2370
                                }
                                choice_28_state = (bool)(choice_27_state);  // #2371 #2372
                            } else {
                                choice_28_state = false;  // #2373
                            }
                            const bool choice_28 = (bool)(choice_28_state);  // #2374
                            float blue_5_state = 0.0f;  // #2375
                            float green_5_state = 0.0f;  // #2376
                            int32_t invalid_1_state = 0;  // #2377
                            float red_5_state = 0.0f;  // #2378
                            if (choice_28) {  // #1111
                                const float x_2 = (u * (float)(lw_1)) - 0.5f;  // #934 #935 #936
                                const float y_2 = (v * (float)(lh_1)) - 0.5f;  // #937 #938 #939
                                const int64_t truncated = (int64_t)(x_2);  // #940
                                const bool cmp_59 = (float)(truncated) > x_2;  // #941 #942
                                int64_t x0_1_state = 0LL;  // #2379
                                if (cmp_59) {  // #946
                                    x0_1_state = truncated - 1LL;  // #943 #2380
                                } else {
                                    x0_1_state = truncated;  // #2381
                                }
                                const int64_t x0_1 = (int64_t)(x0_1_state);  // #2382
                                const int64_t truncated_2 = (int64_t)(y_2);  // #947
                                const bool cmp_60 = (float)(truncated_2) > y_2;  // #948 #949
                                int64_t y0_1_state = 0LL;  // #2383
                                if (cmp_60) {  // #953
                                    y0_1_state = truncated_2 - 1LL;  // #950 #2384
                                } else {
                                    y0_1_state = truncated_2;  // #2385
                                }
                                const int64_t y0_1 = (int64_t)(y0_1_state);  // #2386
                                const float ax_1 = x_2 - (float)(x0_1);  // #954 #955
                                const float ay_1 = y_2 - (float)(y0_1);  // #956 #957
                                const bool cmp_61 = x0_1 < 0LL;  // #961
                                int64_t xa_state = 0LL;  // #2387
                                if (cmp_61) {  // #970
                                    xa_state = x0_1 + lw_1;  // #962 #2388
                                } else {
                                    const bool cmp_62 = x0_1 >= lw_1;  // #963
                                    int64_t result_3_state = 0LL;  // #2389
                                    if (cmp_62) {  // #967
                                        result_3_state = x0_1 - lw_1;  // #964 #2390
                                    } else {
                                        result_3_state = x0_1;  // #2391
                                    }
                                    xa_state = (int64_t)(result_3_state);  // #2392 #2393
                                }
                                const int64_t xa = (int64_t)(xa_state);  // #2394
                                const int64_t add_112 = x0_1 + 1LL;  // #971
                                const bool cmp_63 = add_112 < 0LL;  // #975
                                int64_t xb_state = 0LL;  // #2395
                                if (cmp_63) {  // #984
                                    xb_state = add_112 + lw_1;  // #976 #2396
                                } else {
                                    const bool cmp_64 = add_112 >= lw_1;  // #977
                                    int64_t result_7_state = 0LL;  // #2397
                                    if (cmp_64) {  // #981
                                        result_7_state = add_112 - lw_1;  // #978 #2398
                                    } else {
                                        result_7_state = add_112;  // #2399
                                    }
                                    xb_state = (int64_t)(result_7_state);  // #2400 #2401
                                }
                                const int64_t xb = (int64_t)(xb_state);  // #2402
                                const bool cmp_65 = y0_1 < 0LL;  // #988
                                int64_t ya_state = 0LL;  // #2403
                                if (cmp_65) {  // #997
                                    ya_state = y0_1 + lh_1;  // #989 #2404
                                } else {
                                    const bool cmp_66 = y0_1 >= lh_1;  // #990
                                    int64_t result_11_state = 0LL;  // #2405
                                    if (cmp_66) {  // #994
                                        result_11_state = y0_1 - lh_1;  // #991 #2406
                                    } else {
                                        result_11_state = y0_1;  // #2407
                                    }
                                    ya_state = (int64_t)(result_11_state);  // #2408 #2409
                                }
                                const int64_t ya = (int64_t)(ya_state);  // #2410
                                const int64_t add_113 = y0_1 + 1LL;  // #998
                                const bool cmp_67 = add_113 < 0LL;  // #1002
                                int64_t yb_state = 0LL;  // #2411
                                if (cmp_67) {  // #1011
                                    yb_state = add_113 + lh_1;  // #1003 #2412
                                } else {
                                    const bool cmp_68 = add_113 >= lh_1;  // #1004
                                    int64_t result_15_state = 0LL;  // #2413
                                    if (cmp_68) {  // #1008
                                        result_15_state = add_113 - lh_1;  // #1005 #2414
                                    } else {
                                        result_15_state = add_113;  // #2415
                                    }
                                    yb_state = (int64_t)(result_15_state);  // #2416 #2417
                                }
                                const int64_t yb = (int64_t)(yb_state);  // #2418
                                const int64_t last_5 = (lo_1 + (Max(ya, yb) * lw_1)) + Max(xa, xb);  // #1012 #1013 #1014 #1015 #1016
                                const bool cmp_69 = last_5 < texels;  // #1017
                                float blue_4_state = 0.0f;  // #2419
                                float green_4_state = 0.0f;  // #2420
                                int32_t invalid_state = 0;  // #2421
                                float red_4_state = 0.0f;  // #2422
                                if (cmp_69) {  // #1108
                                    const int64_t add_115 = lo_1 + (ya * lw_1);  // #1018 #1019
                                    const int64_t i00_1 = 3LL * (add_115 + xa);  // #1020 #1021
                                    const int64_t i01_1 = 3LL * (add_115 + xb);  // #1024 #1025
                                    const int64_t add_119 = lo_1 + (yb * lw_1);  // #1026 #1027
                                    const int64_t i10_1 = 3LL * (add_119 + xa);  // #1028 #1029
                                    const int64_t i11_1 = 3LL * (add_119 + xb);  // #1032 #1033
                                    const float p00_3 = atlas.load(i00_1);  // #1036
                                    const float p01_3 = atlas.load(i01_1);  // #1039
                                    const float p10_3 = atlas.load(i10_1);  // #1042
                                    const float p11_3 = atlas.load(i11_1);  // #1045
                                    const float red_3 = (((p00_3 * (1.0f - ax_1)) + (p01_3 * ax_1)) * (1.0f - ay_1)) + (((p10_3 * (1.0f - ax_1)) + (p11_3 * ax_1)) * ay_1);  // #1046 #1047 #1048 #1049 #1050 #1051 #1052 #1053 #1054 #1055 #1056 #1057
                                    const float p00_4 = atlas.load(i00_1 + 1LL);  // #1058 #1060
                                    const float p01_4 = atlas.load(i01_1 + 1LL);  // #1061 #1063
                                    const float p10_4 = atlas.load(i10_1 + 1LL);  // #1064 #1066
                                    const float p11_4 = atlas.load(i11_1 + 1LL);  // #1067 #1069
                                    const float green_3 = (((p00_4 * (1.0f - ax_1)) + (p01_4 * ax_1)) * (1.0f - ay_1)) + (((p10_4 * (1.0f - ax_1)) + (p11_4 * ax_1)) * ay_1);  // #1070 #1071 #1072 #1073 #1074 #1075 #1076 #1077 #1078 #1079 #1080 #1081
                                    const float p00_5 = atlas.load(i00_1 + 2LL);  // #1082 #1084
                                    const float p01_5 = atlas.load(i01_1 + 2LL);  // #1085 #1087
                                    const float p10_5 = atlas.load(i10_1 + 2LL);  // #1088 #1090
                                    const float p11_5 = atlas.load(i11_1 + 2LL);  // #1091 #1093
                                    blue_4_state = (((p00_5 * (1.0f - ax_1)) + (p01_5 * ax_1)) * (1.0f - ay_1)) + (((p10_5 * (1.0f - ax_1)) + (p11_5 * ax_1)) * ay_1);  // #1094 #1095 #1096 #1097 #1098 #1099 #1100 #1101 #1102 #1103 #1104 #1105 #2423
                                    green_4_state = green_3;  // #2424
                                    invalid_state = 0;  // #2425
                                    red_4_state = red_3;  // #2426
                                } else {
                                    blue_4_state = blue_2;  // #2427
                                    green_4_state = green_2;  // #2428
                                    invalid_state = 1;  // #2429
                                    red_4_state = red_2;  // #2430
                                }
                                const float blue_4 = (float)(blue_4_state);  // #2431
                                const float green_4 = (float)(green_4_state);  // #2432
                                const int32_t invalid = (int32_t)(invalid_state);  // #2433
                                const float red_4 = (float)(red_4_state);  // #2434
                                blue_5_state = blue_4;  // #2435
                                green_5_state = green_4;  // #2436
                                invalid_1_state = invalid;  // #2437
                                red_5_state = red_4;  // #2438
                            } else {
                                blue_5_state = blue_2;  // #2439
                                green_5_state = green_2;  // #2440
                                invalid_1_state = 1;  // #2441
                                red_5_state = red_2;  // #2442
                            }
                            const float blue_5 = (float)(blue_5_state);  // #2443
                            const float green_5 = (float)(green_5_state);  // #2444
                            const int32_t invalid_1 = (int32_t)(invalid_1_state);  // #2445
                            const float red_5 = (float)(red_5_state);  // #2446
                            blue_6_state = blue_5;  // #2447
                            error_2_state = invalid_1;  // #2448
                            green_6_state = green_5;  // #2449
                            red_6_state = red_5;  // #2450
                        }
                        const float blue_6 = (float)(blue_6_state);  // #2451
                        const int32_t error_2 = (int32_t)(error_2_state);  // #2452
                        const float green_6 = (float)(green_6_state);  // #2453
                        const float red_6 = (float)(red_6_state);  // #2454
                        const int32_t texture_error_6 = texture_error_carry_1 | error_2;  // #1115
                        const bool cmp_70 = blend > 0.0f;  // #1116
                        float b_1_state = 0.0f;  // #2455
                        float g_state = 0.0f;  // #2456
                        int64_t hh_3_state = 0LL;  // #2457
                        int64_t high_key_2_state = 0LL;  // #2458
                        int64_t ho_3_state = 0LL;  // #2459
                        int64_t hw_3_state = 0LL;  // #2460
                        float r_state = 0.0f;  // #2461
                        int32_t texture_error_9_state = 0;  // #2462
                        if (cmp_70) {  // #1548
                            const bool cmp_71 = high != low;  // #1117
                            float hb_state = 0.0f;  // #2463
                            float hg_state = 0.0f;  // #2464
                            int64_t hh_2_state = 0LL;  // #2465
                            int64_t high_key_1_state = 0LL;  // #2466
                            int64_t ho_2_state = 0LL;  // #2467
                            float hr_state = 0.0f;  // #2468
                            int64_t hw_2_state = 0LL;  // #2469
                            int32_t texture_error_8_state = 0;  // #2470
                            if (cmp_71) {  // #1533
                                const int64_t index_1 = start + high;  // #1118
                                const bool cmp_72 = index_1 != high_key_carry;  // #1119
                                int64_t hh_1_state = 0LL;  // #2471
                                int64_t high_key_state = 0LL;  // #2472
                                int64_t ho_1_state = 0LL;  // #2473
                                int64_t hw_1_state = 0LL;  // #2474
                                if (cmp_72) {  // #1128
                                    const int64_t hw = mip_widths.load(index_1);  // #1121
                                    const int64_t hh = mip_heights.load(index_1);  // #1123
                                    const int64_t ho = mip_offsets.load(index_1);  // #1125
                                    hh_1_state = hh;  // #2475
                                    high_key_state = index_1;  // #2476
                                    ho_1_state = ho;  // #2477
                                    hw_1_state = hw;  // #2478
                                } else {
                                    hh_1_state = hh_carry;  // #2479
                                    high_key_state = high_key_carry;  // #2480
                                    ho_1_state = ho_carry;  // #2481
                                    hw_1_state = hw_carry;  // #2482
                                }
                                const int64_t hh_1 = (int64_t)(hh_1_state);  // #2483
                                const int64_t high_key = (int64_t)(high_key_state);  // #2484
                                const int64_t ho_1 = (int64_t)(ho_1_state);  // #2485
                                const int64_t hw_1 = (int64_t)(hw_1_state);  // #2486
                                const float cast_48 = (float)(0.0f);  // #1129
                                const float cast_49 = (float)(0.0f);  // #1130
                                const float cast_50 = (float)(0.0f);  // #1131
                                const bool cmp_73 = hw_1 > 0LL;  // #1133
                                bool choice_34_state = false;  // #2487
                                if (cmp_73) {  // #1159
                                    const bool cmp_74 = hh_1 > 0LL;  // #1134
                                    bool choice_33_state = false;  // #2488
                                    if (cmp_74) {  // #1156
                                        const bool cmp_75 = hw_1 < 8388608LL;  // #1135
                                        bool choice_32_state = false;  // #2489
                                        if (cmp_75) {  // #1153
                                            const bool cmp_76 = hh_1 < 8388608LL;  // #1136
                                            bool choice_31_state = false;  // #2490
                                            if (cmp_76) {  // #1150
                                                const bool cmp_77 = ho_1 >= 0LL;  // #1137
                                                bool choice_30_state = false;  // #2491
                                                if (cmp_77) {  // #1147
                                                    const bool cmp_78 = (ho_1 + (hw_1 * hh_1)) <= texels;  // #1138 #1139 #1140
                                                    bool choice_29_state = false;  // #2492
                                                    if (cmp_78) {  // #1144
                                                        choice_29_state = texels <= 715827882LL;  // #1141 #2493
                                                    } else {
                                                        choice_29_state = false;  // #2494
                                                    }
                                                    choice_30_state = (bool)(choice_29_state);  // #2495 #2496
                                                } else {
                                                    choice_30_state = false;  // #2497
                                                }
                                                choice_31_state = (bool)(choice_30_state);  // #2498 #2499
                                            } else {
                                                choice_31_state = false;  // #2500
                                            }
                                            choice_32_state = (bool)(choice_31_state);  // #2501 #2502
                                        } else {
                                            choice_32_state = false;  // #2503
                                        }
                                        choice_33_state = (bool)(choice_32_state);  // #2504 #2505
                                    } else {
                                        choice_33_state = false;  // #2506
                                    }
                                    choice_34_state = (bool)(choice_33_state);  // #2507 #2508
                                } else {
                                    choice_34_state = false;  // #2509
                                }
                                const bool choice_34 = (bool)(choice_34_state);  // #2510
                                float blue_13_state = 0.0f;  // #2511
                                int32_t error_5_state = 0;  // #2512
                                float green_13_state = 0.0f;  // #2513
                                float red_13_state = 0.0f;  // #2514
                                if (choice_34) {  // #1529
                                    const bool cmp_80 = u >= 0.0f;  // #1160
                                    bool choice_37_state = false;  // #2515
                                    if (cmp_80) {  // #1172
                                        const bool cmp_81 = u <= 1.0f;  // #1161
                                        bool choice_36_state = false;  // #2516
                                        if (cmp_81) {  // #1169
                                            const bool cmp_82 = v >= 0.0f;  // #1162
                                            bool choice_35_state = false;  // #2517
                                            if (cmp_82) {  // #1166
                                                choice_35_state = v <= 1.0f;  // #1163 #2518
                                            } else {
                                                choice_35_state = false;  // #2519
                                            }
                                            choice_36_state = (bool)(choice_35_state);  // #2520 #2521
                                        } else {
                                            choice_36_state = false;  // #2522
                                        }
                                        choice_37_state = (bool)(choice_36_state);  // #2523 #2524
                                    } else {
                                        choice_37_state = false;  // #2525
                                    }
                                    const bool choice_37 = (bool)(choice_37_state);  // #2526
                                    float blue_8_state = 0.0f;  // #2527
                                    int32_t error_4_state = 0;  // #2528
                                    float green_8_state = 0.0f;  // #2529
                                    float red_8_state = 0.0f;  // #2530
                                    if (choice_37) {  // #1303
                                        const int32_t w_7 = (int32_t)(hw_1);  // #1173
                                        const int32_t h_6 = (int32_t)(hh_1);  // #1174
                                        const float x_3 = (u * (float)(w_7)) - 0.5f;  // #1175 #1176 #1177
                                        const float y_3 = (v * (float)(h_6)) - 0.5f;  // #1178 #1179 #1180
                                        const bool cmp_84 = x_3 >= 0.0f;  // #1181
                                        int32_t x0_2_state = 0;  // #2531
                                        if (cmp_84) {  // #1185
                                            x0_2_state = (int32_t)(x_3);  // #1182 #2532
                                        } else {
                                            x0_2_state = -1;  // #2533
                                        }
                                        const int32_t x0_2 = (int32_t)(x0_2_state);  // #2534
                                        const bool cmp_85 = y_3 >= 0.0f;  // #1186
                                        int32_t y0_2_state = 0;  // #2535
                                        if (cmp_85) {  // #1190
                                            y0_2_state = (int32_t)(y_3);  // #1187 #2536
                                        } else {
                                            y0_2_state = -1;  // #2537
                                        }
                                        const int32_t y0_2 = (int32_t)(y0_2_state);  // #2538
                                        const int32_t x1_1 = x0_2 + 1;  // #1191
                                        const int32_t y1_1 = y0_2 + 1;  // #1192
                                        const float ax_2 = x_3 - (float)(x0_2);  // #1193 #1194
                                        const float ay_2 = y_3 - (float)(y0_2);  // #1195 #1196
                                        const bool cmp_86 = x0_2 >= 0;  // #1197
                                        int32_t lx_1_state = 0;  // #2539
                                        if (cmp_86) {  // #1201
                                            lx_1_state = x0_2;  // #2540
                                        } else {
                                            lx_1_state = w_7 - 1;  // #1198 #2541
                                        }
                                        const int32_t lx_1 = (int32_t)(lx_1_state);  // #2542
                                        const bool cmp_87 = x1_1 < w_7;  // #1202
                                        int32_t rx_1_state = 0;  // #2543
                                        if (cmp_87) {  // #1205
                                            rx_1_state = x1_1;  // #2544
                                        } else {
                                            rx_1_state = 0;  // #2545
                                        }
                                        const int32_t rx_1 = (int32_t)(rx_1_state);  // #2546
                                        const bool cmp_88 = y0_2 >= 0;  // #1206
                                        int32_t ly_1_state = 0;  // #2547
                                        if (cmp_88) {  // #1210
                                            ly_1_state = y0_2;  // #2548
                                        } else {
                                            ly_1_state = h_6 - 1;  // #1207 #2549
                                        }
                                        const int32_t ly_1 = (int32_t)(ly_1_state);  // #2550
                                        const bool cmp_89 = y1_1 < h_6;  // #1211
                                        int32_t ry_1_state = 0;  // #2551
                                        if (cmp_89) {  // #1214
                                            ry_1_state = y1_1;  // #2552
                                        } else {
                                            ry_1_state = 0;  // #2553
                                        }
                                        const int32_t ry_1 = (int32_t)(ry_1_state);  // #2554
                                        const int32_t cast_57 = (int32_t)(ho_1);  // #1215
                                        const int32_t row0_1 = cast_57 + (ly_1 * w_7);  // #1216 #1217
                                        const int32_t row1_1 = cast_57 + (ry_1 * w_7);  // #1219 #1220
                                        const int32_t i00_2 = 3 * (row0_1 + lx_1);  // #1221 #1222
                                        const int32_t i01_2 = 3 * (row0_1 + rx_1);  // #1223 #1224
                                        const int32_t i10_2 = 3 * (row1_1 + lx_1);  // #1225 #1226
                                        const int32_t i11_2 = 3 * (row1_1 + rx_1);  // #1227 #1228
                                        const float p00_6 = atlas.load(i00_2);  // #1231
                                        const float p01_6 = atlas.load(i01_2);  // #1234
                                        const float p10_6 = atlas.load(i10_2);  // #1237
                                        const float p11_6 = atlas.load(i11_2);  // #1240
                                        const float red_7 = (((p00_6 * (1.0f - ax_2)) + (p01_6 * ax_2)) * (1.0f - ay_2)) + (((p10_6 * (1.0f - ax_2)) + (p11_6 * ax_2)) * ay_2);  // #1241 #1242 #1243 #1244 #1245 #1246 #1247 #1248 #1249 #1250 #1251 #1252
                                        const float p00_7 = atlas.load(i00_2 + 1);  // #1253 #1255
                                        const float p01_7 = atlas.load(i01_2 + 1);  // #1256 #1258
                                        const float p10_7 = atlas.load(i10_2 + 1);  // #1259 #1261
                                        const float p11_7 = atlas.load(i11_2 + 1);  // #1262 #1264
                                        const float green_7 = (((p00_7 * (1.0f - ax_2)) + (p01_7 * ax_2)) * (1.0f - ay_2)) + (((p10_7 * (1.0f - ax_2)) + (p11_7 * ax_2)) * ay_2);  // #1265 #1266 #1267 #1268 #1269 #1270 #1271 #1272 #1273 #1274 #1275 #1276
                                        const float p00_8 = atlas.load(i00_2 + 2);  // #1277 #1279
                                        const float p01_8 = atlas.load(i01_2 + 2);  // #1280 #1282
                                        const float p10_8 = atlas.load(i10_2 + 2);  // #1283 #1285
                                        const float p11_8 = atlas.load(i11_2 + 2);  // #1286 #1288
                                        blue_8_state = (((p00_8 * (1.0f - ax_2)) + (p01_8 * ax_2)) * (1.0f - ay_2)) + (((p10_8 * (1.0f - ax_2)) + (p11_8 * ax_2)) * ay_2);  // #1289 #1290 #1291 #1292 #1293 #1294 #1295 #1296 #1297 #1298 #1299 #1300 #2555
                                        error_4_state = 0;  // #2556
                                        green_8_state = green_7;  // #2557
                                        red_8_state = red_7;  // #2558
                                    } else {
                                        blue_8_state = cast_50;  // #2559
                                        error_4_state = 1;  // #2560
                                        green_8_state = cast_49;  // #2561
                                        red_8_state = cast_48;  // #2562
                                    }
                                    const float blue_8 = (float)(blue_8_state);  // #2563
                                    const int32_t error_4 = (int32_t)(error_4_state);  // #2564
                                    const float green_8 = (float)(green_8_state);  // #2565
                                    const float red_8 = (float)(red_8_state);  // #2566
                                    blue_13_state = blue_8;  // #2567
                                    error_5_state = error_4;  // #2568
                                    green_13_state = green_8;  // #2569
                                    red_13_state = red_8;  // #2570
                                } else {
                                    const float red_9 = (float)(0.0f);  // #1304
                                    const float green_9 = (float)(0.0f);  // #1305
                                    const float blue_9 = (float)(0.0f);  // #1306
                                    const bool cmp_90 = u >= 0.0f;  // #1307
                                    bool choice_47_state = false;  // #2571
                                    if (cmp_90) {  // #1348
                                        const bool cmp_91 = u <= 1.0f;  // #1308
                                        bool choice_46_state = false;  // #2572
                                        if (cmp_91) {  // #1345
                                            const bool cmp_92 = v >= 0.0f;  // #1309
                                            bool choice_45_state = false;  // #2573
                                            if (cmp_92) {  // #1342
                                                const bool cmp_93 = v <= 1.0f;  // #1310
                                                bool choice_44_state = false;  // #2574
                                                if (cmp_93) {  // #1339
                                                    const bool cmp_94 = hw_1 > 0LL;  // #1311
                                                    bool choice_43_state = false;  // #2575
                                                    if (cmp_94) {  // #1336
                                                        const bool cmp_95 = hh_1 > 0LL;  // #1312
                                                        bool choice_42_state = false;  // #2576
                                                        if (cmp_95) {  // #1333
                                                            const bool cmp_96 = hw_1 < 2147483648LL;  // #1313
                                                            bool choice_41_state = false;  // #2577
                                                            if (cmp_96) {  // #1330
                                                                const bool cmp_97 = hh_1 < 2147483648LL;  // #1314
                                                                bool choice_40_state = false;  // #2578
                                                                if (cmp_97) {  // #1327
                                                                    const bool cmp_98 = (hw_1 * hh_1) < 2147483648LL;  // #1315 #1316
                                                                    bool choice_39_state = false;  // #2579
                                                                    if (cmp_98) {  // #1324
                                                                        const bool cmp_99 = ho_1 >= 0LL;  // #1317
                                                                        bool choice_38_state = false;  // #2580
                                                                        if (cmp_99) {  // #1321
                                                                            choice_38_state = ho_1 < texels;  // #1318 #2581
                                                                        } else {
                                                                            choice_38_state = false;  // #2582
                                                                        }
                                                                        choice_39_state = (bool)(choice_38_state);  // #2583 #2584
                                                                    } else {
                                                                        choice_39_state = false;  // #2585
                                                                    }
                                                                    choice_40_state = (bool)(choice_39_state);  // #2586 #2587
                                                                } else {
                                                                    choice_40_state = false;  // #2588
                                                                }
                                                                choice_41_state = (bool)(choice_40_state);  // #2589 #2590
                                                            } else {
                                                                choice_41_state = false;  // #2591
                                                            }
                                                            choice_42_state = (bool)(choice_41_state);  // #2592 #2593
                                                        } else {
                                                            choice_42_state = false;  // #2594
                                                        }
                                                        choice_43_state = (bool)(choice_42_state);  // #2595 #2596
                                                    } else {
                                                        choice_43_state = false;  // #2597
                                                    }
                                                    choice_44_state = (bool)(choice_43_state);  // #2598 #2599
                                                } else {
                                                    choice_44_state = false;  // #2600
                                                }
                                                choice_45_state = (bool)(choice_44_state);  // #2601 #2602
                                            } else {
                                                choice_45_state = false;  // #2603
                                            }
                                            choice_46_state = (bool)(choice_45_state);  // #2604 #2605
                                        } else {
                                            choice_46_state = false;  // #2606
                                        }
                                        choice_47_state = (bool)(choice_46_state);  // #2607 #2608
                                    } else {
                                        choice_47_state = false;  // #2609
                                    }
                                    const bool choice_47 = (bool)(choice_47_state);  // #2610
                                    float blue_12_state = 0.0f;  // #2611
                                    float green_12_state = 0.0f;  // #2612
                                    int32_t invalid_3_state = 0;  // #2613
                                    float red_12_state = 0.0f;  // #2614
                                    if (choice_47) {  // #1526
                                        const float x_4 = (u * (float)(hw_1)) - 0.5f;  // #1349 #1350 #1351
                                        const float y_4 = (v * (float)(hh_1)) - 0.5f;  // #1352 #1353 #1354
                                        const int64_t truncated_4 = (int64_t)(x_4);  // #1355
                                        const bool cmp_101 = (float)(truncated_4) > x_4;  // #1356 #1357
                                        int64_t x0_3_state = 0LL;  // #2615
                                        if (cmp_101) {  // #1361
                                            x0_3_state = truncated_4 - 1LL;  // #1358 #2616
                                        } else {
                                            x0_3_state = truncated_4;  // #2617
                                        }
                                        const int64_t x0_3 = (int64_t)(x0_3_state);  // #2618
                                        const int64_t truncated_6 = (int64_t)(y_4);  // #1362
                                        const bool cmp_102 = (float)(truncated_6) > y_4;  // #1363 #1364
                                        int64_t y0_3_state = 0LL;  // #2619
                                        if (cmp_102) {  // #1368
                                            y0_3_state = truncated_6 - 1LL;  // #1365 #2620
                                        } else {
                                            y0_3_state = truncated_6;  // #2621
                                        }
                                        const int64_t y0_3 = (int64_t)(y0_3_state);  // #2622
                                        const float ax_3 = x_4 - (float)(x0_3);  // #1369 #1370
                                        const float ay_3 = y_4 - (float)(y0_3);  // #1371 #1372
                                        const bool cmp_103 = x0_3 < 0LL;  // #1376
                                        int64_t xa_1_state = 0LL;  // #2623
                                        if (cmp_103) {  // #1385
                                            xa_1_state = x0_3 + hw_1;  // #1377 #2624
                                        } else {
                                            const bool cmp_104 = x0_3 >= hw_1;  // #1378
                                            int64_t result_19_state = 0LL;  // #2625
                                            if (cmp_104) {  // #1382
                                                result_19_state = x0_3 - hw_1;  // #1379 #2626
                                            } else {
                                                result_19_state = x0_3;  // #2627
                                            }
                                            xa_1_state = (int64_t)(result_19_state);  // #2628 #2629
                                        }
                                        const int64_t xa_1 = (int64_t)(xa_1_state);  // #2630
                                        const int64_t add_164 = x0_3 + 1LL;  // #1386
                                        const bool cmp_105 = add_164 < 0LL;  // #1390
                                        int64_t xb_1_state = 0LL;  // #2631
                                        if (cmp_105) {  // #1399
                                            xb_1_state = add_164 + hw_1;  // #1391 #2632
                                        } else {
                                            const bool cmp_106 = add_164 >= hw_1;  // #1392
                                            int64_t result_23_state = 0LL;  // #2633
                                            if (cmp_106) {  // #1396
                                                result_23_state = add_164 - hw_1;  // #1393 #2634
                                            } else {
                                                result_23_state = add_164;  // #2635
                                            }
                                            xb_1_state = (int64_t)(result_23_state);  // #2636 #2637
                                        }
                                        const int64_t xb_1 = (int64_t)(xb_1_state);  // #2638
                                        const bool cmp_107 = y0_3 < 0LL;  // #1403
                                        int64_t ya_1_state = 0LL;  // #2639
                                        if (cmp_107) {  // #1412
                                            ya_1_state = y0_3 + hh_1;  // #1404 #2640
                                        } else {
                                            const bool cmp_108 = y0_3 >= hh_1;  // #1405
                                            int64_t result_27_state = 0LL;  // #2641
                                            if (cmp_108) {  // #1409
                                                result_27_state = y0_3 - hh_1;  // #1406 #2642
                                            } else {
                                                result_27_state = y0_3;  // #2643
                                            }
                                            ya_1_state = (int64_t)(result_27_state);  // #2644 #2645
                                        }
                                        const int64_t ya_1 = (int64_t)(ya_1_state);  // #2646
                                        const int64_t add_165 = y0_3 + 1LL;  // #1413
                                        const bool cmp_109 = add_165 < 0LL;  // #1417
                                        int64_t yb_1_state = 0LL;  // #2647
                                        if (cmp_109) {  // #1426
                                            yb_1_state = add_165 + hh_1;  // #1418 #2648
                                        } else {
                                            const bool cmp_npub = add_165 >= hh_1;  // #1419
                                            int64_t result_31_state = 0LL;  // #2649
                                            if (cmp_npub) {  // #1423
                                                result_31_state = add_165 - hh_1;  // #1420 #2650
                                            } else {
                                                result_31_state = add_165;  // #2651
                                            }
                                            yb_1_state = (int64_t)(result_31_state);  // #2652 #2653
                                        }
                                        const int64_t yb_1 = (int64_t)(yb_1_state);  // #2654
                                        const int64_t last_6 = (ho_1 + (Max(ya_1, yb_1) * hw_1)) + Max(xa_1, xb_1);  // #1427 #1428 #1429 #1430 #1431
                                        const bool cmp_111 = last_6 < texels;  // #1432
                                        float blue_11_state = 0.0f;  // #2655
                                        float green_11_state = 0.0f;  // #2656
                                        int32_t invalid_2_state = 0;  // #2657
                                        float red_11_state = 0.0f;  // #2658
                                        if (cmp_111) {  // #1523
                                            const int64_t add_167 = ho_1 + (ya_1 * hw_1);  // #1433 #1434
                                            const int64_t i00_3 = 3LL * (add_167 + xa_1);  // #1435 #1436
                                            const int64_t i01_3 = 3LL * (add_167 + xb_1);  // #1439 #1440
                                            const int64_t add_171 = ho_1 + (yb_1 * hw_1);  // #1441 #1442
                                            const int64_t i10_3 = 3LL * (add_171 + xa_1);  // #1443 #1444
                                            const int64_t i11_3 = 3LL * (add_171 + xb_1);  // #1447 #1448
                                            const float p00_9 = atlas.load(i00_3);  // #1451
                                            const float p01_9 = atlas.load(i01_3);  // #1454
                                            const float p10_9 = atlas.load(i10_3);  // #1457
                                            const float p11_9 = atlas.load(i11_3);  // #1460
                                            const float red_10 = (((p00_9 * (1.0f - ax_3)) + (p01_9 * ax_3)) * (1.0f - ay_3)) + (((p10_9 * (1.0f - ax_3)) + (p11_9 * ax_3)) * ay_3);  // #1461 #1462 #1463 #1464 #1465 #1466 #1467 #1468 #1469 #1470 #1471 #1472
                                            const float p00_10 = atlas.load(i00_3 + 1LL);  // #1473 #1475
                                            const float p01_10 = atlas.load(i01_3 + 1LL);  // #1476 #1478
                                            const float p10_10 = atlas.load(i10_3 + 1LL);  // #1479 #1481
                                            const float p11_10 = atlas.load(i11_3 + 1LL);  // #1482 #1484
                                            const float green_10 = (((p00_10 * (1.0f - ax_3)) + (p01_10 * ax_3)) * (1.0f - ay_3)) + (((p10_10 * (1.0f - ax_3)) + (p11_10 * ax_3)) * ay_3);  // #1485 #1486 #1487 #1488 #1489 #1490 #1491 #1492 #1493 #1494 #1495 #1496
                                            const float p00_11 = atlas.load(i00_3 + 2LL);  // #1497 #1499
                                            const float p01_11 = atlas.load(i01_3 + 2LL);  // #1500 #1502
                                            const float p10_11 = atlas.load(i10_3 + 2LL);  // #1503 #1505
                                            const float p11_11 = atlas.load(i11_3 + 2LL);  // #1506 #1508
                                            blue_11_state = (((p00_11 * (1.0f - ax_3)) + (p01_11 * ax_3)) * (1.0f - ay_3)) + (((p10_11 * (1.0f - ax_3)) + (p11_11 * ax_3)) * ay_3);  // #1509 #1510 #1511 #1512 #1513 #1514 #1515 #1516 #1517 #1518 #1519 #1520 #2659
                                            green_11_state = green_10;  // #2660
                                            invalid_2_state = 0;  // #2661
                                            red_11_state = red_10;  // #2662
                                        } else {
                                            blue_11_state = blue_9;  // #2663
                                            green_11_state = green_9;  // #2664
                                            invalid_2_state = 1;  // #2665
                                            red_11_state = red_9;  // #2666
                                        }
                                        const float blue_11 = (float)(blue_11_state);  // #2667
                                        const float green_11 = (float)(green_11_state);  // #2668
                                        const int32_t invalid_2 = (int32_t)(invalid_2_state);  // #2669
                                        const float red_11 = (float)(red_11_state);  // #2670
                                        blue_12_state = blue_11;  // #2671
                                        green_12_state = green_11;  // #2672
                                        invalid_3_state = invalid_2;  // #2673
                                        red_12_state = red_11;  // #2674
                                    } else {
                                        blue_12_state = blue_9;  // #2675
                                        green_12_state = green_9;  // #2676
                                        invalid_3_state = 1;  // #2677
                                        red_12_state = red_9;  // #2678
                                    }
                                    const float blue_12 = (float)(blue_12_state);  // #2679
                                    const float green_12 = (float)(green_12_state);  // #2680
                                    const int32_t invalid_3 = (int32_t)(invalid_3_state);  // #2681
                                    const float red_12 = (float)(red_12_state);  // #2682
                                    blue_13_state = blue_12;  // #2683
                                    error_5_state = invalid_3;  // #2684
                                    green_13_state = green_12;  // #2685
                                    red_13_state = red_12;  // #2686
                                }
                                const float blue_13 = (float)(blue_13_state);  // #2687
                                const int32_t error_5 = (int32_t)(error_5_state);  // #2688
                                const float green_13 = (float)(green_13_state);  // #2689
                                const float red_13 = (float)(red_13_state);  // #2690
                                const int32_t texture_error_7 = texture_error_6 | error_5;  // #1530
                                hb_state = blue_13;  // #2691
                                hg_state = green_13;  // #2692
                                hh_2_state = hh_1;  // #2693
                                high_key_1_state = high_key;  // #2694
                                ho_2_state = ho_1;  // #2695
                                hr_state = red_13;  // #2696
                                hw_2_state = hw_1;  // #2697
                                texture_error_8_state = texture_error_7;  // #2698
                            } else {
                                hb_state = blue_6;  // #2699
                                hg_state = green_6;  // #2700
                                hh_2_state = hh_carry;  // #2701
                                high_key_1_state = high_key_carry;  // #2702
                                ho_2_state = ho_carry;  // #2703
                                hr_state = red_6;  // #2704
                                hw_2_state = hw_carry;  // #2705
                                texture_error_8_state = texture_error_6;  // #2706
                            }
                            const float hb = (float)(hb_state);  // #2707
                            const float hg = (float)(hg_state);  // #2708
                            const int64_t hh_2 = (int64_t)(hh_2_state);  // #2709
                            const int64_t high_key_1 = (int64_t)(high_key_1_state);  // #2710
                            const int64_t ho_2 = (int64_t)(ho_2_state);  // #2711
                            const float hr = (float)(hr_state);  // #2712
                            const int64_t hw_2 = (int64_t)(hw_2_state);  // #2713
                            const int32_t texture_error_8 = (int32_t)(texture_error_8_state);  // #2714
                            const float add_193 = (red_6 * (1.0f - blend)) + (hr * blend);  // #1534 #1535 #1536 #1537
                            const float add_194 = (green_6 * (1.0f - blend)) + (hg * blend);  // #1538 #1539 #1540 #1541
                            b_1_state = (blue_6 * (1.0f - blend)) + (hb * blend);  // #1542 #1543 #1544 #1545 #2715
                            g_state = add_194;  // #2716
                            hh_3_state = hh_2;  // #2717
                            high_key_2_state = high_key_1;  // #2718
                            ho_3_state = ho_2;  // #2719
                            hw_3_state = hw_2;  // #2720
                            r_state = add_193;  // #2721
                            texture_error_9_state = texture_error_8;  // #2722
                        } else {
                            b_1_state = blue_6;  // #2723
                            g_state = green_6;  // #2724
                            hh_3_state = hh_carry;  // #2725
                            high_key_2_state = high_key_carry;  // #2726
                            ho_3_state = ho_carry;  // #2727
                            hw_3_state = hw_carry;  // #2728
                            r_state = red_6;  // #2729
                            texture_error_9_state = texture_error_6;  // #2730
                        }
                        const float b_1 = (float)(b_1_state);  // #2731
                        const float g = (float)(g_state);  // #2732
                        const int64_t hh_3 = (int64_t)(hh_3_state);  // #2733
                        const int64_t high_key_2 = (int64_t)(high_key_2_state);  // #2734
                        const int64_t ho_3 = (int64_t)(ho_3_state);  // #2735
                        const int64_t hw_3 = (int64_t)(hw_3_state);  // #2736
                        const float r = (float)(r_state);  // #2737
                        const int32_t texture_error_9 = (int32_t)(texture_error_9_state);  // #2738
                        b_2_state = b_1;  // #2739
                        g_1_state = g;  // #2740
                        hh_4_state = hh_3;  // #2741
                        high_key_3_state = high_key_2;  // #2742
                        ho_4_state = ho_3;  // #2743
                        hw_4_state = hw_3;  // #2744
                        lh_2_state = lh_1;  // #2745
                        lo_2_state = lo_1;  // #2746
                        low_key_1_state = low_key;  // #2747
                        lw_2_state = lw_1;  // #2748
                        r_1_state = r;  // #2749
                        texture_error_10_state = texture_error_9;  // #2750
                    } else {
                        b_2_state = cast_24;  // #2751
                        g_1_state = cast_23;  // #2752
                        hh_4_state = hh_carry;  // #2753
                        high_key_3_state = high_key_carry;  // #2754
                        ho_4_state = ho_carry;  // #2755
                        hw_4_state = hw_carry;  // #2756
                        lh_2_state = lh_carry;  // #2757
                        lo_2_state = lo_carry;  // #2758
                        low_key_1_state = low_key_carry;  // #2759
                        lw_2_state = lw_carry;  // #2760
                        r_1_state = cast_22;  // #2761
                        texture_error_10_state = texture_error_carry_1;  // #2762
                    }
                    const float b_2 = (float)(b_2_state);  // #2763
                    const float g_1 = (float)(g_1_state);  // #2764
                    const int64_t hh_4 = (int64_t)(hh_4_state);  // #2765
                    const int64_t high_key_3 = (int64_t)(high_key_3_state);  // #2766
                    const int64_t ho_4 = (int64_t)(ho_4_state);  // #2767
                    const int64_t hw_4 = (int64_t)(hw_4_state);  // #2768
                    const int64_t lh_2 = (int64_t)(lh_2_state);  // #2769
                    const int64_t lo_2 = (int64_t)(lo_2_state);  // #2770
                    const int64_t low_key_1 = (int64_t)(low_key_1_state);  // #2771
                    const int64_t lw_2 = (int64_t)(lw_2_state);  // #2772
                    const float r_1 = (float)(r_1_state);  // #2773
                    const int32_t texture_error_10 = (int32_t)(texture_error_10_state);  // #2774
                    colors.store(lane_2, (float)(r_1 * base_r_2));  // #1552 #1554
                    colors.store(64 + lane_2, (float)(g_1 * base_g_2));  // #1557 #1555 #1558
                    colors.store(128 + lane_2, (float)(b_2 * base_b_2));  // #1561 #1559 #1562
                    hh_5_state = hh_4;  // #2775
                    high_key_4_state = high_key_3;  // #2776
                    ho_5_state = ho_4;  // #2777
                    hw_5_state = hw_4;  // #2778
                    lh_3_state = lh_2;  // #2779
                    lo_3_state = lo_2;  // #2780
                    low_key_2_state = low_key_1;  // #2781
                    lw_3_state = lw_2;  // #2782
                    texture_error_11_state = texture_error_10;  // #2783
                } else {
                    hh_5_state = hh_carry;  // #2784
                    high_key_4_state = high_key_carry;  // #2785
                    ho_5_state = ho_carry;  // #2786
                    hw_5_state = hw_carry;  // #2787
                    lh_3_state = lh_carry;  // #2788
                    lo_3_state = lo_carry;  // #2789
                    low_key_2_state = low_key_carry;  // #2790
                    lw_3_state = lw_carry;  // #2791
                    texture_error_11_state = texture_error_carry_1;  // #2792
                }
                const int64_t hh_5 = (int64_t)(hh_5_state);  // #2793
                const int64_t high_key_4 = (int64_t)(high_key_4_state);  // #2794
                const int64_t ho_5 = (int64_t)(ho_5_state);  // #2795
                const int64_t hw_5 = (int64_t)(hw_5_state);  // #2796
                const int64_t lh_3 = (int64_t)(lh_3_state);  // #2797
                const int64_t lo_3 = (int64_t)(lo_3_state);  // #2798
                const int64_t low_key_2 = (int64_t)(low_key_2_state);  // #2799
                const int64_t lw_3 = (int64_t)(lw_3_state);  // #2800
                const int32_t texture_error_11 = (int32_t)(texture_error_11_state);  // #2801
                base_b_3_state = base_b_2;  // #2802
                base_g_3_state = base_g_2;  // #2803
                base_r_3_state = base_r_2;  // #2804
                hh_6_state = hh_5;  // #2805
                high_key_5_state = high_key_4;  // #2806
                ho_6_state = ho_5;  // #2807
                hw_6_state = hw_5;  // #2808
                last_7_state = last_4;  // #2809
                lh_4_state = lh_3;  // #2810
                lo_4_state = lo_3;  // #2811
                low_key_3_state = low_key_2;  // #2812
                lw_4_state = lw_3;  // #2813
                owner_2_state = owner_1;  // #2814
                shade_error_6_state = shade_error_5;  // #2815
                slot_8_state = slot_7;  // #2816
                texture_error_12_state = texture_error_11;  // #2817
                top_5_state = top_4;  // #2818
            } else {
                base_b_3_state = base_b_carry;  // #2819
                base_g_3_state = base_g_carry;  // #2820
                base_r_3_state = base_r_carry;  // #2821
                hh_6_state = hh_carry;  // #2822
                high_key_5_state = high_key_carry;  // #2823
                ho_6_state = ho_carry;  // #2824
                hw_6_state = hw_carry;  // #2825
                last_7_state = last_carry_1;  // #2826
                lh_4_state = lh_carry;  // #2827
                lo_4_state = lo_carry;  // #2828
                low_key_3_state = low_key_carry;  // #2829
                lw_4_state = lw_carry;  // #2830
                owner_2_state = owner_carry;  // #2831
                shade_error_6_state = shade_error_carry_1;  // #2832
                slot_8_state = slot_carry_1;  // #2833
                texture_error_12_state = texture_error_carry_1;  // #2834
                top_5_state = top_carry;  // #2835
            }
            const float base_b_3 = (float)(base_b_3_state);  // #2836
            const float base_g_3 = (float)(base_g_3_state);  // #2837
            const float base_r_3 = (float)(base_r_3_state);  // #2838
            const int64_t hh_6 = (int64_t)(hh_6_state);  // #2839
            const int64_t high_key_5 = (int64_t)(high_key_5_state);  // #2840
            const int64_t ho_6 = (int64_t)(ho_6_state);  // #2841
            const int64_t hw_6 = (int64_t)(hw_6_state);  // #2842
            const int32_t last_7 = (int32_t)(last_7_state);  // #2843
            const int64_t lh_4 = (int64_t)(lh_4_state);  // #2844
            const int64_t lo_4 = (int64_t)(lo_4_state);  // #2845
            const int64_t low_key_3 = (int64_t)(low_key_3_state);  // #2846
            const int64_t lw_4 = (int64_t)(lw_4_state);  // #2847
            const int32_t owner_2 = (int32_t)(owner_2_state);  // #2848
            const int32_t shade_error_6 = (int32_t)(shade_error_6_state);  // #2849
            const int32_t slot_8 = (int32_t)(slot_8_state);  // #2850
            const int32_t texture_error_12 = (int32_t)(texture_error_12_state);  // #2851
            const int64_t top_5 = (int64_t)(top_5_state);  // #2852
            base_b_4_state = base_b_3;  // #2853
            base_g_4_state = base_g_3;  // #2854
            base_r_4_state = base_r_3;  // #2855
            hh_7_state = hh_6;  // #2856
            high_key_6_state = high_key_5;  // #2857
            ho_7_state = ho_6;  // #2858
            hw_7_state = hw_6;  // #2859
            last_8_state = last_7;  // #2860
            lh_5_state = lh_4;  // #2861
            lo_5_state = lo_4;  // #2862
            low_key_4_state = low_key_3;  // #2863
            lw_5_state = lw_4;  // #2864
            owner_3_state = owner_2;  // #2865
            shade_error_7_state = shade_error_6;  // #2866
            slot_9_state = slot_8;  // #2867
            texture_error_13_state = texture_error_12;  // #2868
            top_6_state = top_5;  // #2869
        }
        const int32_t shade_error_7 = (int32_t)(shade_error_7_state);  // #2871
        const int32_t texture_error_13 = (int32_t)(texture_error_13_state);  // #2872
        PipeBarrier<PIPE_ALL>();  // #1571
        vmul(colors.ptr(), colors.ptr(), factors.ptr(), (uint8_t)(3), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)8, (uint8_t)8, (uint8_t)0);  // #1572
        PipeBarrier<PIPE_V>();  // #1573
        const Tensor<float, Position::UB> view_31 = colors;  // #1574
        ResetMask();  // #1575
        vgather((__ubuf__ uint32_t*)(flat.ptr()), interleave.ptr(), (uint32_t)((uint64_t)(view_31.ptr()) + (uint64_t)(0)), (uint16_t)8, (uint8_t)(3));  // #1575
        PipeBarrier<PIPE_V>();  // #1576
        SetMaskCount();  // #1577
        SetVectorMask(192);  // #1577
        vmaxs(flat.ptr(), flat.ptr(), (float)(0.0f), (uint8_t)(3), (uint16_t)1, (uint16_t)1, (uint8_t)8, (uint8_t)8, false, false);  // #1577
        SetMaskNorm();  // #1577
        ResetMask();  // #1577
        PipeBarrier<PIPE_V>();  // #1578
        SetMaskCount();  // #1579
        SetVectorMask(192);  // #1579
        vmins(flat.ptr(), flat.ptr(), (float)(1.0f), (uint8_t)(3), (uint16_t)1, (uint16_t)1, (uint8_t)8, (uint8_t)8, false, false);  // #1579
        SetMaskNorm();  // #1579
        ResetMask();  // #1579
        PipeBarrier<PIPE_V>();  // #1580
        SetMaskCount();  // #1581
        SetVectorMask(192);  // #1581
        vmuls(flat.ptr(), flat.ptr(), (float)(255.0f), (uint8_t)(3), (uint16_t)1, (uint16_t)1, (uint16_t)8, (uint16_t)8);  // #1581
        SetMaskNorm();  // #1581
        ResetMask();  // #1581
        PipeBarrier<PIPE_V>();  // #1582
        SetMaskCount();  // #1583
        SetVectorMask(192);  // #1583
        vadds(flat.ptr(), flat.ptr(), (float)(0.5f), (uint8_t)(3), (uint16_t)1, (uint16_t)1, (uint16_t)8, (uint16_t)8);  // #1583
        SetMaskNorm();  // #1583
        ResetMask();  // #1583
        PipeBarrier<PIPE_V>();  // #1584
        SetMaskCount();  // #1585
        SetVectorMask(192);  // #1585
        vconv_f322s16z(integers.ptr(), flat.ptr(), (uint8_t)(3), (uint16_t)1, (uint16_t)1, (uint16_t)4, (uint16_t)8);  // #1585
        SetMaskNorm();  // #1585
        ResetMask();  // #1585
        PipeBarrier<PIPE_V>();  // #1586
        SetMaskCount();  // #1587
        SetVectorMask(192);  // #1587
        vconv_s162f16(half_.ptr(), integers.ptr(), (uint8_t)(2), (uint16_t)1, (uint16_t)1, (uint16_t)8, (uint16_t)8);  // #1587
        SetMaskNorm();  // #1587
        ResetMask();  // #1587
        PipeBarrier<PIPE_V>();  // #1588
        SetMaskCount();  // #1589
        SetVectorMask(192);  // #1589
        vconv_f162u8z(packed.ptr(), half_.ptr(), (uint8_t)(2), (uint16_t)1, (uint16_t)1, (uint16_t)4, (uint16_t)8);  // #1589
        SetMaskNorm();  // #1589
        ResetMask();  // #1589
        shade_flags.store(0, (int32_t)(shade_error_3 | shade_error_7));  // #1590 #1592
        sample_flags.store(0, (int32_t)(texture_error_5 | texture_error_13));  // #1593 #1595
        PipeBarrier<PIPE_ALL>();  // #1596
        const int32_t mul_257 = 3 * first;  // #1597
        const GMTensor<uint8_t> view_32 = rgb[((view * rgb_pitch) + mul_257)];  // #1601 #1598 #1599 #1600
        ub_to_gm_pad(view_32, packed, 1, 3 * valid, 0, 0);  // #1602 #1603
        const GMTensor<int32_t> view_33 = visible_triangles[((view * pixel_pitch) + first)];  // #1606
        ub_to_gm_pad(view_33, ids, 1, valid * 4, 0, 0);  // #2876 #1607
        const GMTensor<int64_t> view_34 = visible_depth[((view * pixel_pitch) + first)];  // #1610
        ub_to_gm_pad(view_34, bits, 1, valid * 8, 0, 0);  // #2877 #1611
        const GMTensor<int32_t> view_35 = shade_status[((view * (blocks * 8)) + (group * 8))];  // #1614
        ub_to_gm_pad(view_35, shade_flags, 1, 32, 0, 0);  // #1615
        const GMTensor<int32_t> view_36 = sample_status[((view * (blocks * 8)) + (group * 8))];  // #1618
        ub_to_gm_pad(view_36, sample_flags, 1, 32, 0, 0);  // #1619
        PipeBarrier<PIPE_ALL>();  // #1620
    }
    return;  // #1623
}
