#include "robocasa_batch_emit_row_spans_tiling.h"
#include "register/op_def_registry.h"
#include "tiling/tiling_api.h"
#include <algorithm>
#include <cstdint>

namespace optiling {
static ge::graphStatus TilingFunc(gert::TilingContext* context)
{
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    uint32_t coreNum = ascendcPlatform.GetCoreNumAiv();
    RobocasaBatchEmitRowSpansTilingData tiling;
    auto attrs = context->GetAttrs();
    const int32_t slot_capacity = (int32_t)*attrs->GetAttrPointer<int64_t>(0);
    tiling.set_slot_capacity(slot_capacity);
    const int32_t group_count = (int32_t)*attrs->GetAttrPointer<int64_t>(1);
    tiling.set_group_count(group_count);
    const int32_t entry_capacity = (int32_t)*attrs->GetAttrPointer<int64_t>(2);
    tiling.set_entry_capacity(entry_capacity);
    const int32_t max_side = (int32_t)*attrs->GetAttrPointer<int64_t>(3);
    tiling.set_max_side(max_side);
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
    const int32_t slot_capacity = (int32_t)*attrs->GetAttrPointer<int64_t>(0);
    (void)slot_capacity;
    const int32_t group_count = (int32_t)*attrs->GetAttrPointer<int64_t>(1);
    (void)group_count;
    const int32_t entry_capacity = (int32_t)*attrs->GetAttrPointer<int64_t>(2);
    (void)entry_capacity;
    const int32_t max_side = (int32_t)*attrs->GetAttrPointer<int64_t>(3);
    (void)max_side;
    const int32_t views = (int32_t)*attrs->GetAttrPointer<int64_t>(4);
    (void)views;
    gert::Shape* entries_shape = context->GetOutputShape(0);
    entries_shape->SetDimNum(0);
    entries_shape->AppendDim(views);
    entries_shape->AppendDim(6);
    entries_shape->AppendDim(entry_capacity);
    return GRAPH_SUCCESS;
}

static ge::graphStatus InferDataType(gert::InferDataTypeContext* context)
{
    context->SetOutputDataType(0, ge::DT_INT32);
    return GRAPH_SUCCESS;
}
}

namespace ops {
class RobocasaBatchEmitRowSpans : public OpDef {
public:
    explicit RobocasaBatchEmitRowSpans(const char* name) : OpDef(name)
    {
        this->Input("slot_geometry")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("slot_info")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("group_ranges")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("slot_extent")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("entries")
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
        this->Attr("entry_capacity")
            .AttrType(REQUIRED)
            .Int(0);
        this->Attr("max_side")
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

OP_ADD(RobocasaBatchEmitRowSpans);
}
