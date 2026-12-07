#include "robocasa_batch_cull_chunks_tiling.h"
#include "register/op_def_registry.h"
#include "tiling/tiling_api.h"
#include <algorithm>
#include <cstdint>

namespace optiling {
static ge::graphStatus TilingFunc(gert::TilingContext* context)
{
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    uint32_t coreNum = ascendcPlatform.GetCoreNumAiv();
    RobocasaBatchCullChunksTilingData tiling;
    auto attrs = context->GetAttrs();
    const int32_t chunk_count = (int32_t)*attrs->GetAttrPointer<int64_t>(0);
    tiling.set_chunk_count(chunk_count);
    const int32_t pose_count = (int32_t)*attrs->GetAttrPointer<int64_t>(1);
    tiling.set_pose_count(pose_count);
    const int32_t group_count = (int32_t)*attrs->GetAttrPointer<int64_t>(2);
    tiling.set_group_count(group_count);
    const int32_t views = (int32_t)*attrs->GetAttrPointer<int64_t>(3);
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
    const int32_t chunk_count = (int32_t)*attrs->GetAttrPointer<int64_t>(0);
    (void)chunk_count;
    const int32_t pose_count = (int32_t)*attrs->GetAttrPointer<int64_t>(1);
    (void)pose_count;
    const int32_t group_count = (int32_t)*attrs->GetAttrPointer<int64_t>(2);
    (void)group_count;
    const int32_t views = (int32_t)*attrs->GetAttrPointer<int64_t>(3);
    (void)views;
    gert::Shape* scratch_shape = context->GetOutputShape(0);
    scratch_shape->SetDimNum(0);
    scratch_shape->AppendDim(views);
    scratch_shape->AppendDim(group_count);
    scratch_shape->AppendDim(256);
    gert::Shape* counts_shape = context->GetOutputShape(1);
    counts_shape->SetDimNum(0);
    counts_shape->AppendDim(views);
    counts_shape->AppendDim(group_count);
    counts_shape->AppendDim(8);
    return GRAPH_SUCCESS;
}

static ge::graphStatus InferDataType(gert::InferDataTypeContext* context)
{
    context->SetOutputDataType(0, ge::DT_INT32);
    context->SetOutputDataType(1, ge::DT_INT32);
    return GRAPH_SUCCESS;
}
}

namespace ops {
class RobocasaBatchCullChunks : public OpDef {
public:
    explicit RobocasaBatchCullChunks(const char* name) : OpDef(name)
    {
        this->Input("owners")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT64})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("centers")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("radii")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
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
        this->Input("camera")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("scratch")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("counts")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Attr("chunk_count")
            .AttrType(REQUIRED)
            .Int(0);
        this->Attr("pose_count")
            .AttrType(REQUIRED)
            .Int(0);
        this->Attr("group_count")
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

OP_ADD(RobocasaBatchCullChunks);
}
