#include "calvin_batch_shade_tiling.h"
#include "register/op_def_registry.h"
#include "tiling/tiling_api.h"
#include <algorithm>
#include <cstdint>

namespace optiling {
static ge::graphStatus TilingFunc(gert::TilingContext* context)
{
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    uint32_t coreNum = ascendcPlatform.GetCoreNumAiv();
    CalvinBatchShadeTilingData tiling;
    auto attrs = context->GetAttrs();
    const int32_t pixels = (int32_t)*attrs->GetAttrPointer<int64_t>(0);
    tiling.set_pixels(pixels);
    const int32_t width = (int32_t)*attrs->GetAttrPointer<int64_t>(1);
    tiling.set_width(width);
    const int32_t pixel_pitch = (int32_t)*attrs->GetAttrPointer<int64_t>(2);
    tiling.set_pixel_pitch(pixel_pitch);
    const int32_t vertex_count = (int32_t)*attrs->GetAttrPointer<int64_t>(3);
    tiling.set_vertex_count(vertex_count);
    const int32_t vertex_pitch = (int32_t)*attrs->GetAttrPointer<int64_t>(4);
    tiling.set_vertex_pitch(vertex_pitch);
    const int32_t triangle_count = (int32_t)*attrs->GetAttrPointer<int64_t>(5);
    tiling.set_triangle_count(triangle_count);
    const int32_t entity_count = (int32_t)*attrs->GetAttrPointer<int64_t>(6);
    tiling.set_entity_count(entity_count);
    const int32_t ray_count = (int32_t)*attrs->GetAttrPointer<int64_t>(7);
    tiling.set_ray_count(ray_count);
    const int32_t blocks = (int32_t)*attrs->GetAttrPointer<int64_t>(8);
    tiling.set_blocks(blocks);
    const int32_t mip_elements = (int32_t)*attrs->GetAttrPointer<int64_t>(9);
    tiling.set_mip_elements(mip_elements);
    const int32_t slot_count = (int32_t)*attrs->GetAttrPointer<int64_t>(10);
    tiling.set_slot_count(slot_count);
    const int32_t mip_stride = (int32_t)*attrs->GetAttrPointer<int64_t>(11);
    tiling.set_mip_stride(mip_stride);
    const int64_t texture_elements = (int64_t)*attrs->GetAttrPointer<int64_t>(12);
    tiling.set_texture_elements(texture_elements);
    const int32_t rgb_pitch = (int32_t)*attrs->GetAttrPointer<int64_t>(13);
    tiling.set_rgb_pitch(rgb_pitch);
    const int32_t views = (int32_t)*attrs->GetAttrPointer<int64_t>(14);
    tiling.set_views(views);
    if (coreNum == 0 || (40) > coreNum) return ge::GRAPH_FAILED;
    context->SetBlockDim(40);
    tiling.SaveToBuffer(context->GetRawTilingData()->GetData(), context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());
    size_t userWorkspaceSize = 0;
    size_t sysWorkspaceSize = static_cast<size_t>(ascendcPlatform.GetLibApiWorkSpaceSize());
    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    currentWorkspace[0] = userWorkspaceSize + sysWorkspaceSize;
    (void)coreNum;
    return ge::GRAPH_SUCCESS;
}
}

namespace ge {
static ge::graphStatus InferShape(gert::InferShapeContext* context)
{
    auto attrs = context->GetAttrs();
    const int32_t pixels = (int32_t)*attrs->GetAttrPointer<int64_t>(0);
    (void)pixels;
    const int32_t width = (int32_t)*attrs->GetAttrPointer<int64_t>(1);
    (void)width;
    const int32_t pixel_pitch = (int32_t)*attrs->GetAttrPointer<int64_t>(2);
    (void)pixel_pitch;
    const int32_t vertex_count = (int32_t)*attrs->GetAttrPointer<int64_t>(3);
    (void)vertex_count;
    const int32_t vertex_pitch = (int32_t)*attrs->GetAttrPointer<int64_t>(4);
    (void)vertex_pitch;
    const int32_t triangle_count = (int32_t)*attrs->GetAttrPointer<int64_t>(5);
    (void)triangle_count;
    const int32_t entity_count = (int32_t)*attrs->GetAttrPointer<int64_t>(6);
    (void)entity_count;
    const int32_t ray_count = (int32_t)*attrs->GetAttrPointer<int64_t>(7);
    (void)ray_count;
    const int32_t blocks = (int32_t)*attrs->GetAttrPointer<int64_t>(8);
    (void)blocks;
    const int32_t mip_elements = (int32_t)*attrs->GetAttrPointer<int64_t>(9);
    (void)mip_elements;
    const int32_t slot_count = (int32_t)*attrs->GetAttrPointer<int64_t>(10);
    (void)slot_count;
    const int32_t mip_stride = (int32_t)*attrs->GetAttrPointer<int64_t>(11);
    (void)mip_stride;
    const int64_t texture_elements = (int64_t)*attrs->GetAttrPointer<int64_t>(12);
    (void)texture_elements;
    const int32_t rgb_pitch = (int32_t)*attrs->GetAttrPointer<int64_t>(13);
    (void)rgb_pitch;
    const int32_t views = (int32_t)*attrs->GetAttrPointer<int64_t>(14);
    (void)views;
    gert::Shape* rgb_shape = context->GetOutputShape(0);
    rgb_shape->SetDimNum(0);
    rgb_shape->AppendDim(views);
    rgb_shape->AppendDim(rgb_pitch);
    gert::Shape* visible_triangles_shape = context->GetOutputShape(1);
    visible_triangles_shape->SetDimNum(0);
    visible_triangles_shape->AppendDim(views);
    visible_triangles_shape->AppendDim(pixel_pitch);
    gert::Shape* visible_depth_shape = context->GetOutputShape(2);
    visible_depth_shape->SetDimNum(0);
    visible_depth_shape->AppendDim(views);
    visible_depth_shape->AppendDim(pixel_pitch);
    gert::Shape* shade_status_shape = context->GetOutputShape(3);
    shade_status_shape->SetDimNum(0);
    shade_status_shape->AppendDim(views);
    shade_status_shape->AppendDim(blocks);
    shade_status_shape->AppendDim(8);
    gert::Shape* sample_status_shape = context->GetOutputShape(4);
    sample_status_shape->SetDimNum(0);
    sample_status_shape->AppendDim(views);
    sample_status_shape->AppendDim(blocks);
    sample_status_shape->AppendDim(8);
    return GRAPH_SUCCESS;
}

static ge::graphStatus InferDataType(gert::InferDataTypeContext* context)
{
    context->SetOutputDataType(0, ge::DT_UINT8);
    context->SetOutputDataType(1, ge::DT_INT32);
    context->SetOutputDataType(2, ge::DT_INT64);
    context->SetOutputDataType(3, ge::DT_INT32);
    context->SetOutputDataType(4, ge::DT_INT32);
    return GRAPH_SUCCESS;
}
}

namespace ops {
class CalvinBatchShade : public OpDef {
public:
    explicit CalvinBatchShade(const char* name) : OpDef(name)
    {
        this->Input("triangles")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("depth")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT64})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("vertices")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("faces")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT64})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("owners")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("uv")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("texture_slots")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("entity_rgb")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("cameras")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("far_planes")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("rays")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("light")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("mip_widths")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT64})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("mip_heights")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT64})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("mip_offsets")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT64})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("level_counts")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT64})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("atlas")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("rgb")
            .ParamType(REQUIRED)
            .DataType({ge::DT_UINT8})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("visible_triangles")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("visible_depth")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT64})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("shade_status")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("sample_status")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Attr("pixels")
            .AttrType(REQUIRED)
            .Int(0);
        this->Attr("width")
            .AttrType(REQUIRED)
            .Int(0);
        this->Attr("pixel_pitch")
            .AttrType(REQUIRED)
            .Int(0);
        this->Attr("vertex_count")
            .AttrType(REQUIRED)
            .Int(0);
        this->Attr("vertex_pitch")
            .AttrType(REQUIRED)
            .Int(0);
        this->Attr("triangle_count")
            .AttrType(REQUIRED)
            .Int(0);
        this->Attr("entity_count")
            .AttrType(REQUIRED)
            .Int(0);
        this->Attr("ray_count")
            .AttrType(REQUIRED)
            .Int(0);
        this->Attr("blocks")
            .AttrType(REQUIRED)
            .Int(0);
        this->Attr("mip_elements")
            .AttrType(REQUIRED)
            .Int(0);
        this->Attr("slot_count")
            .AttrType(REQUIRED)
            .Int(0);
        this->Attr("mip_stride")
            .AttrType(REQUIRED)
            .Int(0);
        this->Attr("texture_elements")
            .AttrType(REQUIRED)
            .Int(0);
        this->Attr("rgb_pitch")
            .AttrType(REQUIRED)
            .Int(0);
        this->Attr("views")
            .AttrType(REQUIRED)
            .Int(0);
        this->SetInferShape(ge::InferShape).SetInferDataType(ge::InferDataType);

        this->AICore().SetTiling(optiling::TilingFunc);
        OpAICoreConfig aicoreConfig;
        this->AICore().AddConfig("ascend910b", aicoreConfig);
    }
};

OP_ADD(CalvinBatchShade);
}
