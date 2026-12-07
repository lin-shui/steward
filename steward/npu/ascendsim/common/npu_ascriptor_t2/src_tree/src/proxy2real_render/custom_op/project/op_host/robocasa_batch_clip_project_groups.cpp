#include "robocasa_batch_clip_project_groups_tiling.h"
#include "register/op_def_registry.h"
#include "tiling/tiling_api.h"
#include <algorithm>
#include <cstdint>

namespace optiling {
static ge::graphStatus TilingFunc(gert::TilingContext* context)
{
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    uint32_t coreNum = ascendcPlatform.GetCoreNumAiv();
    RobocasaBatchClipProjectGroupsTilingData tiling;
    auto attrs = context->GetAttrs();
    const int32_t chunk_capacity = (int32_t)*attrs->GetAttrPointer<int64_t>(0);
    tiling.set_chunk_capacity(chunk_capacity);
    const int32_t face_capacity = (int32_t)*attrs->GetAttrPointer<int64_t>(1);
    tiling.set_face_capacity(face_capacity);
    const int32_t vertex_count = (int32_t)*attrs->GetAttrPointer<int64_t>(2);
    tiling.set_vertex_count(vertex_count);
    const int32_t attribute_capacity = (int32_t)*attrs->GetAttrPointer<int64_t>(3);
    tiling.set_attribute_capacity(attribute_capacity);
    const int32_t scratch_capacity = (int32_t)*attrs->GetAttrPointer<int64_t>(4);
    tiling.set_scratch_capacity(scratch_capacity);
    const int32_t group_count = (int32_t)*attrs->GetAttrPointer<int64_t>(5);
    tiling.set_group_count(group_count);
    const int32_t face_base = (int32_t)*attrs->GetAttrPointer<int64_t>(6);
    tiling.set_face_base(face_base);
    const int32_t triangle_count = (int32_t)*attrs->GetAttrPointer<int64_t>(7);
    tiling.set_triangle_count(triangle_count);
    const int32_t triangle_base = (int32_t)*attrs->GetAttrPointer<int64_t>(8);
    tiling.set_triangle_base(triangle_base);
    const int32_t attribute_base = (int32_t)*attrs->GetAttrPointer<int64_t>(9);
    tiling.set_attribute_base(attribute_base);
    const int32_t vertex_pitch = (int32_t)*attrs->GetAttrPointer<int64_t>(10);
    tiling.set_vertex_pitch(vertex_pitch);
    const int32_t views = (int32_t)*attrs->GetAttrPointer<int64_t>(11);
    tiling.set_views(views);
    const int32_t exempt_views = (int32_t)*attrs->GetAttrPointer<int64_t>(12);
    tiling.set_exempt_views(exempt_views);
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
    const int32_t chunk_capacity = (int32_t)*attrs->GetAttrPointer<int64_t>(0);
    (void)chunk_capacity;
    const int32_t face_capacity = (int32_t)*attrs->GetAttrPointer<int64_t>(1);
    (void)face_capacity;
    const int32_t vertex_count = (int32_t)*attrs->GetAttrPointer<int64_t>(2);
    (void)vertex_count;
    const int32_t attribute_capacity = (int32_t)*attrs->GetAttrPointer<int64_t>(3);
    (void)attribute_capacity;
    const int32_t scratch_capacity = (int32_t)*attrs->GetAttrPointer<int64_t>(4);
    (void)scratch_capacity;
    const int32_t group_count = (int32_t)*attrs->GetAttrPointer<int64_t>(5);
    (void)group_count;
    const int32_t face_base = (int32_t)*attrs->GetAttrPointer<int64_t>(6);
    (void)face_base;
    const int32_t triangle_count = (int32_t)*attrs->GetAttrPointer<int64_t>(7);
    (void)triangle_count;
    const int32_t triangle_base = (int32_t)*attrs->GetAttrPointer<int64_t>(8);
    (void)triangle_base;
    const int32_t attribute_base = (int32_t)*attrs->GetAttrPointer<int64_t>(9);
    (void)attribute_base;
    const int32_t vertex_pitch = (int32_t)*attrs->GetAttrPointer<int64_t>(10);
    (void)vertex_pitch;
    const int32_t views = (int32_t)*attrs->GetAttrPointer<int64_t>(11);
    (void)views;
    const int32_t exempt_views = (int32_t)*attrs->GetAttrPointer<int64_t>(12);
    (void)exempt_views;
    gert::Shape* scratch_f_shape = context->GetOutputShape(0);
    scratch_f_shape->SetDimNum(0);
    scratch_f_shape->AppendDim(views);
    scratch_f_shape->AppendDim(11);
    scratch_f_shape->AppendDim(scratch_capacity);
    gert::Shape* scratch_i_shape = context->GetOutputShape(1);
    scratch_i_shape->SetDimNum(0);
    scratch_i_shape->AppendDim(views);
    scratch_i_shape->AppendDim(6);
    scratch_i_shape->AppendDim(scratch_capacity);
    gert::Shape* counts_shape = context->GetOutputShape(2);
    counts_shape->SetDimNum(0);
    counts_shape->AppendDim(views);
    counts_shape->AppendDim(group_count);
    counts_shape->AppendDim(8);
    return GRAPH_SUCCESS;
}

static ge::graphStatus InferDataType(gert::InferDataTypeContext* context)
{
    context->SetOutputDataType(0, ge::DT_FLOAT);
    context->SetOutputDataType(1, ge::DT_INT32);
    context->SetOutputDataType(2, ge::DT_INT32);
    return GRAPH_SUCCESS;
}
}

namespace ops {
class RobocasaBatchClipProjectGroups : public OpDef {
public:
    explicit RobocasaBatchClipProjectGroups(const char* name) : OpDef(name)
    {
        this->Input("chunks")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("chunk_extent")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("faces")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT64})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("vertices")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("exempt")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT8})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("camera")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("scratch_f")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("scratch_i")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("counts")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Attr("chunk_capacity")
            .AttrType(REQUIRED)
            .Int(0);
        this->Attr("face_capacity")
            .AttrType(REQUIRED)
            .Int(0);
        this->Attr("vertex_count")
            .AttrType(REQUIRED)
            .Int(0);
        this->Attr("attribute_capacity")
            .AttrType(REQUIRED)
            .Int(0);
        this->Attr("scratch_capacity")
            .AttrType(REQUIRED)
            .Int(0);
        this->Attr("group_count")
            .AttrType(REQUIRED)
            .Int(0);
        this->Attr("face_base")
            .AttrType(REQUIRED)
            .Int(0);
        this->Attr("triangle_count")
            .AttrType(REQUIRED)
            .Int(0);
        this->Attr("triangle_base")
            .AttrType(REQUIRED)
            .Int(0);
        this->Attr("attribute_base")
            .AttrType(REQUIRED)
            .Int(0);
        this->Attr("vertex_pitch")
            .AttrType(REQUIRED)
            .Int(0);
        this->Attr("views")
            .AttrType(REQUIRED)
            .Int(0);
        this->Attr("exempt_views")
            .AttrType(REQUIRED)
            .Int(0);
        this->SetInferShape(ge::InferShape).SetInferDataType(ge::InferDataType);

        this->AICore().SetTiling(optiling::TilingFunc);
        OpAICoreConfig aicoreConfig;
        this->AICore().AddConfig("ascend910b", aicoreConfig);
    }
};

OP_ADD(RobocasaBatchClipProjectGroups);
}
