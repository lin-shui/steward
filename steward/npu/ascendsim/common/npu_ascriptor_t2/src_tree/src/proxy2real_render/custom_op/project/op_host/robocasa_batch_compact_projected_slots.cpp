#include "robocasa_batch_compact_projected_slots_tiling.h"
#include "register/op_def_registry.h"
#include "tiling/tiling_api.h"
#include <algorithm>
#include <cstdint>

namespace optiling {
static ge::graphStatus TilingFunc(gert::TilingContext* context)
{
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    uint32_t coreNum = ascendcPlatform.GetCoreNumAiv();
    RobocasaBatchCompactProjectedSlotsTilingData tiling;
    auto attrs = context->GetAttrs();
    const int32_t scratch_capacity = (int32_t)*attrs->GetAttrPointer<int64_t>(0);
    tiling.set_scratch_capacity(scratch_capacity);
    const int32_t group_count = (int32_t)*attrs->GetAttrPointer<int64_t>(1);
    tiling.set_group_count(group_count);
    const int32_t slot_capacity = (int32_t)*attrs->GetAttrPointer<int64_t>(2);
    tiling.set_slot_capacity(slot_capacity);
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
    const int32_t scratch_capacity = (int32_t)*attrs->GetAttrPointer<int64_t>(0);
    (void)scratch_capacity;
    const int32_t group_count = (int32_t)*attrs->GetAttrPointer<int64_t>(1);
    (void)group_count;
    const int32_t slot_capacity = (int32_t)*attrs->GetAttrPointer<int64_t>(2);
    (void)slot_capacity;
    const int32_t views = (int32_t)*attrs->GetAttrPointer<int64_t>(3);
    (void)views;
    gert::Shape* sf_shape = context->GetOutputShape(0);
    sf_shape->SetDimNum(0);
    sf_shape->AppendDim(views);
    sf_shape->AppendDim(11);
    sf_shape->AppendDim(slot_capacity);
    gert::Shape* si_shape = context->GetOutputShape(1);
    si_shape->SetDimNum(0);
    si_shape->AppendDim(views);
    si_shape->AppendDim(6);
    si_shape->AppendDim(slot_capacity);
    return GRAPH_SUCCESS;
}

static ge::graphStatus InferDataType(gert::InferDataTypeContext* context)
{
    context->SetOutputDataType(0, ge::DT_FLOAT);
    context->SetOutputDataType(1, ge::DT_INT32);
    return GRAPH_SUCCESS;
}
}

namespace ops {
class RobocasaBatchCompactProjectedSlots : public OpDef {
public:
    explicit RobocasaBatchCompactProjectedSlots(const char* name) : OpDef(name)
    {
        this->Input("scratch_f")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("scratch_i")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("ranges")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("sf")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("si")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Attr("scratch_capacity")
            .AttrType(REQUIRED)
            .Int(0);
        this->Attr("group_count")
            .AttrType(REQUIRED)
            .Int(0);
        this->Attr("slot_capacity")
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

OP_ADD(RobocasaBatchCompactProjectedSlots);
}
