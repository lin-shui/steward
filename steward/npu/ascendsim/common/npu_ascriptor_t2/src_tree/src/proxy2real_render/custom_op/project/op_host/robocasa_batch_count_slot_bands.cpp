#include "robocasa_batch_count_slot_bands_tiling.h"
#include "register/op_def_registry.h"
#include "tiling/tiling_api.h"
#include <algorithm>
#include <cstdint>

namespace optiling {
static ge::graphStatus TilingFunc(gert::TilingContext* context)
{
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    uint32_t coreNum = ascendcPlatform.GetCoreNumAiv();
    RobocasaBatchCountSlotBandsTilingData tiling;
    auto attrs = context->GetAttrs();
    const int32_t slot_capacity = (int32_t)*attrs->GetAttrPointer<int64_t>(0);
    tiling.set_slot_capacity(slot_capacity);
    const int32_t group_count = (int32_t)*attrs->GetAttrPointer<int64_t>(1);
    tiling.set_group_count(group_count);
    const int32_t views = (int32_t)*attrs->GetAttrPointer<int64_t>(2);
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
    const int32_t slot_capacity = (int32_t)*attrs->GetAttrPointer<int64_t>(0);
    (void)slot_capacity;
    const int32_t group_count = (int32_t)*attrs->GetAttrPointer<int64_t>(1);
    (void)group_count;
    const int32_t views = (int32_t)*attrs->GetAttrPointer<int64_t>(2);
    (void)views;
    gert::Shape* counts_shape = context->GetOutputShape(0);
    counts_shape->SetDimNum(0);
    counts_shape->AppendDim(views);
    counts_shape->AppendDim(group_count);
    counts_shape->AppendDim(8);
    return GRAPH_SUCCESS;
}

static ge::graphStatus InferDataType(gert::InferDataTypeContext* context)
{
    context->SetOutputDataType(0, ge::DT_INT32);
    return GRAPH_SUCCESS;
}
}

namespace ops {
class RobocasaBatchCountSlotBands : public OpDef {
public:
    explicit RobocasaBatchCountSlotBands(const char* name) : OpDef(name)
    {
        this->Input("slot_info")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("slot_extent")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("counts")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Attr("slot_capacity")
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

OP_ADD(RobocasaBatchCountSlotBands);
}
