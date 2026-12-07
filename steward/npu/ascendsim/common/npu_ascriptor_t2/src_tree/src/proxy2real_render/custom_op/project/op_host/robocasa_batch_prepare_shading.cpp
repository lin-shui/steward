#include "robocasa_batch_prepare_shading_tiling.h"
#include "register/op_def_registry.h"
#include "tiling/tiling_api.h"
#include <algorithm>
#include <cstdint>

namespace optiling {
static ge::graphStatus TilingFunc(gert::TilingContext* context)
{
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    uint32_t coreNum = ascendcPlatform.GetCoreNumAiv();
    RobocasaBatchPrepareShadingTilingData tiling;
    auto attrs = context->GetAttrs();
    const int32_t pixels = (int32_t)*attrs->GetAttrPointer<int64_t>(0);
    tiling.set_pixels(pixels);
    const int32_t vertex_count = (int32_t)*attrs->GetAttrPointer<int64_t>(1);
    tiling.set_vertex_count(vertex_count);
    const int32_t face_count = (int32_t)*attrs->GetAttrPointer<int64_t>(2);
    tiling.set_face_count(face_count);
    const int32_t attribute_count = (int32_t)*attrs->GetAttrPointer<int64_t>(3);
    tiling.set_attribute_count(attribute_count);
    const int32_t texture_count = (int32_t)*attrs->GetAttrPointer<int64_t>(4);
    tiling.set_texture_count(texture_count);
    const int32_t ray_count = (int32_t)*attrs->GetAttrPointer<int64_t>(5);
    tiling.set_ray_count(ray_count);
    const int32_t pitch = (int32_t)*attrs->GetAttrPointer<int64_t>(6);
    tiling.set_pitch(pitch);
    const int32_t blocks = (int32_t)*attrs->GetAttrPointer<int64_t>(7);
    tiling.set_blocks(blocks);
    const int32_t width = (int32_t)*attrs->GetAttrPointer<int64_t>(8);
    tiling.set_width(width);
    const int32_t triangle_count = (int32_t)*attrs->GetAttrPointer<int64_t>(9);
    tiling.set_triangle_count(triangle_count);
    const int32_t triangle_base = (int32_t)*attrs->GetAttrPointer<int64_t>(10);
    tiling.set_triangle_base(triangle_base);
    const int32_t face_base = (int32_t)*attrs->GetAttrPointer<int64_t>(11);
    tiling.set_face_base(face_base);
    const int32_t attribute_base = (int32_t)*attrs->GetAttrPointer<int64_t>(12);
    tiling.set_attribute_base(attribute_base);
    const int32_t pixel_pitch = (int32_t)*attrs->GetAttrPointer<int64_t>(13);
    tiling.set_pixel_pitch(pixel_pitch);
    const int32_t vertex_pitch = (int32_t)*attrs->GetAttrPointer<int64_t>(14);
    tiling.set_vertex_pitch(vertex_pitch);
    const int32_t views = (int32_t)*attrs->GetAttrPointer<int64_t>(15);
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
    const int32_t vertex_count = (int32_t)*attrs->GetAttrPointer<int64_t>(1);
    (void)vertex_count;
    const int32_t face_count = (int32_t)*attrs->GetAttrPointer<int64_t>(2);
    (void)face_count;
    const int32_t attribute_count = (int32_t)*attrs->GetAttrPointer<int64_t>(3);
    (void)attribute_count;
    const int32_t texture_count = (int32_t)*attrs->GetAttrPointer<int64_t>(4);
    (void)texture_count;
    const int32_t ray_count = (int32_t)*attrs->GetAttrPointer<int64_t>(5);
    (void)ray_count;
    const int32_t pitch = (int32_t)*attrs->GetAttrPointer<int64_t>(6);
    (void)pitch;
    const int32_t blocks = (int32_t)*attrs->GetAttrPointer<int64_t>(7);
    (void)blocks;
    const int32_t width = (int32_t)*attrs->GetAttrPointer<int64_t>(8);
    (void)width;
    const int32_t triangle_count = (int32_t)*attrs->GetAttrPointer<int64_t>(9);
    (void)triangle_count;
    const int32_t triangle_base = (int32_t)*attrs->GetAttrPointer<int64_t>(10);
    (void)triangle_base;
    const int32_t face_base = (int32_t)*attrs->GetAttrPointer<int64_t>(11);
    (void)face_base;
    const int32_t attribute_base = (int32_t)*attrs->GetAttrPointer<int64_t>(12);
    (void)attribute_base;
    const int32_t pixel_pitch = (int32_t)*attrs->GetAttrPointer<int64_t>(13);
    (void)pixel_pitch;
    const int32_t vertex_pitch = (int32_t)*attrs->GetAttrPointer<int64_t>(14);
    (void)vertex_pitch;
    const int32_t views = (int32_t)*attrs->GetAttrPointer<int64_t>(15);
    (void)views;
    gert::Shape* sf_shape = context->GetOutputShape(0);
    sf_shape->SetDimNum(0);
    sf_shape->AppendDim(views);
    sf_shape->AppendDim(13);
    sf_shape->AppendDim(pitch);
    gert::Shape* si_shape = context->GetOutputShape(1);
    si_shape->SetDimNum(0);
    si_shape->AppendDim(views);
    si_shape->AppendDim(5);
    si_shape->AppendDim(pitch);
    gert::Shape* status_shape = context->GetOutputShape(2);
    status_shape->SetDimNum(0);
    status_shape->AppendDim(views);
    status_shape->AppendDim(blocks);
    status_shape->AppendDim(8);
    return GRAPH_SUCCESS;
}

static ge::graphStatus InferDataType(gert::InferDataTypeContext* context)
{
    context->SetOutputDataType(0, ge::DT_FLOAT);
    context->SetOutputDataType(1, ge::DT_INT64);
    context->SetOutputDataType(2, ge::DT_INT32);
    return GRAPH_SUCCESS;
}
}

namespace ops {
class RobocasaBatchPrepareShading : public OpDef {
public:
    explicit RobocasaBatchPrepareShading(const char* name) : OpDef(name)
    {
        this->Input("triangles")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32})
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
        this->Input("rgba")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("mode")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("textures")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("uv")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("directions")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("slots")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT64})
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
        this->Output("sf")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("si")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT64})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("status")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Attr("pixels")
            .AttrType(REQUIRED)
            .Int(0);
        this->Attr("vertex_count")
            .AttrType(REQUIRED)
            .Int(0);
        this->Attr("face_count")
            .AttrType(REQUIRED)
            .Int(0);
        this->Attr("attribute_count")
            .AttrType(REQUIRED)
            .Int(0);
        this->Attr("texture_count")
            .AttrType(REQUIRED)
            .Int(0);
        this->Attr("ray_count")
            .AttrType(REQUIRED)
            .Int(0);
        this->Attr("pitch")
            .AttrType(REQUIRED)
            .Int(0);
        this->Attr("blocks")
            .AttrType(REQUIRED)
            .Int(0);
        this->Attr("width")
            .AttrType(REQUIRED)
            .Int(0);
        this->Attr("triangle_count")
            .AttrType(REQUIRED)
            .Int(0);
        this->Attr("triangle_base")
            .AttrType(REQUIRED)
            .Int(0);
        this->Attr("face_base")
            .AttrType(REQUIRED)
            .Int(0);
        this->Attr("attribute_base")
            .AttrType(REQUIRED)
            .Int(0);
        this->Attr("pixel_pitch")
            .AttrType(REQUIRED)
            .Int(0);
        this->Attr("vertex_pitch")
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

OP_ADD(RobocasaBatchPrepareShading);
}
