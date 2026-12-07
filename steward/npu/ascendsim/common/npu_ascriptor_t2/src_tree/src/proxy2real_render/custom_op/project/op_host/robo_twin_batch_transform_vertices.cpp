#include "robo_twin_batch_transform_vertices_tiling.h"
#include "register/op_def_registry.h"
#include "tiling/tiling_api.h"
#include <algorithm>
#include <cstdint>

namespace optiling {
static ge::graphStatus TilingFunc(gert::TilingContext* context)
{
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    uint32_t coreNum = ascendcPlatform.GetCoreNumAiv();
    RoboTwinBatchTransformVerticesTilingData tiling;
    auto attrs = context->GetAttrs();
    const int32_t vertex_count = (int32_t)*attrs->GetAttrPointer<int64_t>(0);
    tiling.set_vertex_count(vertex_count);
    const int32_t vertex_words = (int32_t)*attrs->GetAttrPointer<int64_t>(1);
    tiling.set_vertex_words(vertex_words);
    const int32_t pose_count = (int32_t)*attrs->GetAttrPointer<int64_t>(2);
    tiling.set_pose_count(pose_count);
    const int32_t vertex_pitch = (int32_t)*attrs->GetAttrPointer<int64_t>(3);
    tiling.set_vertex_pitch(vertex_pitch);
    const int32_t views = (int32_t)*attrs->GetAttrPointer<int64_t>(4);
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
    const int32_t vertex_count = (int32_t)*attrs->GetAttrPointer<int64_t>(0);
    (void)vertex_count;
    const int32_t vertex_words = (int32_t)*attrs->GetAttrPointer<int64_t>(1);
    (void)vertex_words;
    const int32_t pose_count = (int32_t)*attrs->GetAttrPointer<int64_t>(2);
    (void)pose_count;
    const int32_t vertex_pitch = (int32_t)*attrs->GetAttrPointer<int64_t>(3);
    (void)vertex_pitch;
    const int32_t views = (int32_t)*attrs->GetAttrPointer<int64_t>(4);
    (void)views;
    gert::Shape* camera_vertices_shape = context->GetOutputShape(0);
    camera_vertices_shape->SetDimNum(0);
    camera_vertices_shape->AppendDim(views);
    camera_vertices_shape->AppendDim(vertex_pitch);
    gert::Shape* world_vertices_shape = context->GetOutputShape(1);
    world_vertices_shape->SetDimNum(0);
    world_vertices_shape->AppendDim(vertex_pitch);
    return GRAPH_SUCCESS;
}

static ge::graphStatus InferDataType(gert::InferDataTypeContext* context)
{
    context->SetOutputDataType(0, ge::DT_FLOAT);
    context->SetOutputDataType(1, ge::DT_FLOAT);
    return GRAPH_SUCCESS;
}
}

namespace ops {
class RoboTwinBatchTransformVertices : public OpDef {
public:
    explicit RoboTwinBatchTransformVertices(const char* name) : OpDef(name)
    {
        this->Input("vertices")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("entities")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT64})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("poses")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("world_from_camera")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("camera_offsets")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("camera_vertices")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("world_vertices")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Attr("vertex_count")
            .AttrType(REQUIRED)
            .Int(0);
        this->Attr("vertex_words")
            .AttrType(REQUIRED)
            .Int(0);
        this->Attr("pose_count")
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

OP_ADD(RoboTwinBatchTransformVertices);
}
