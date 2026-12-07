#include "robocasa_batch_compact_visible_chunks_tiling.h"
#include "register/op_def_registry.h"
#include "tiling/tiling_api.h"
#include <algorithm>
#include <cstdint>

namespace optiling {
static ge::graphStatus TilingFunc(gert::TilingContext* context)
{
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    uint32_t coreNum = ascendcPlatform.GetCoreNumAiv();
    RobocasaBatchCompactVisibleChunksTilingData tiling;
    auto attrs = context->GetAttrs();
    const int32_t group_count = (int32_t)*attrs->GetAttrPointer<int64_t>(0);
    tiling.set_group_count(group_count);
    const int32_t chunk_capacity = (int32_t)*attrs->GetAttrPointer<int64_t>(1);
    tiling.set_chunk_capacity(chunk_capacity);
    const int32_t views = (int32_t)*attrs->GetAttrPointer<int64_t>(2);
    tiling.set_views(views);
    if (coreNum == 0 || (3) > coreNum) return ge::GRAPH_FAILED;
    context->SetBlockDim(3);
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
    const int32_t group_count = (int32_t)*attrs->GetAttrPointer<int64_t>(0);
    (void)group_count;
    const int32_t chunk_capacity = (int32_t)*attrs->GetAttrPointer<int64_t>(1);
    (void)chunk_capacity;
    const int32_t views = (int32_t)*attrs->GetAttrPointer<int64_t>(2);
    (void)views;
    gert::Shape* chunks_shape = context->GetOutputShape(0);
    chunks_shape->SetDimNum(0);
    chunks_shape->AppendDim(views);
    chunks_shape->AppendDim(chunk_capacity);
    gert::Shape* extent_shape = context->GetOutputShape(1);
    extent_shape->SetDimNum(0);
    extent_shape->AppendDim(views);
    extent_shape->AppendDim(1);
    extent_shape->AppendDim(8);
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
class RobocasaBatchCompactVisibleChunks : public OpDef {
public:
    explicit RobocasaBatchCompactVisibleChunks(const char* name) : OpDef(name)
    {
        this->Input("scratch")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("counts")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("chunks")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("extent")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Attr("group_count")
            .AttrType(REQUIRED)
            .Int(0);
        this->Attr("chunk_capacity")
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

OP_ADD(RobocasaBatchCompactVisibleChunks);
}
