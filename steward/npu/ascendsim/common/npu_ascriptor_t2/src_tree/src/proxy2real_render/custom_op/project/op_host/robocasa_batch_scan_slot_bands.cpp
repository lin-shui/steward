#include "robocasa_batch_scan_slot_bands_tiling.h"
#include "register/op_def_registry.h"
#include "tiling/tiling_api.h"
#include <algorithm>
#include <cstdint>

namespace optiling {
static ge::graphStatus TilingFunc(gert::TilingContext* context)
{
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    uint32_t coreNum = ascendcPlatform.GetCoreNumAiv();
    RobocasaBatchScanSlotBandsTilingData tiling;
    auto attrs = context->GetAttrs();
    const int32_t group_count = (int32_t)*attrs->GetAttrPointer<int64_t>(0);
    tiling.set_group_count(group_count);
    const int32_t entry_capacity = (int32_t)*attrs->GetAttrPointer<int64_t>(1);
    tiling.set_entry_capacity(entry_capacity);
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
    const int32_t entry_capacity = (int32_t)*attrs->GetAttrPointer<int64_t>(1);
    (void)entry_capacity;
    const int32_t views = (int32_t)*attrs->GetAttrPointer<int64_t>(2);
    (void)views;
    gert::Shape* group_ranges_shape = context->GetOutputShape(0);
    group_ranges_shape->SetDimNum(0);
    group_ranges_shape->AppendDim(views);
    group_ranges_shape->AppendDim(group_count);
    group_ranges_shape->AppendDim(8);
    gert::Shape* entry_extent_shape = context->GetOutputShape(1);
    entry_extent_shape->SetDimNum(0);
    entry_extent_shape->AppendDim(views);
    entry_extent_shape->AppendDim(1);
    entry_extent_shape->AppendDim(8);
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
class RobocasaBatchScanSlotBands : public OpDef {
public:
    explicit RobocasaBatchScanSlotBands(const char* name) : OpDef(name)
    {
        this->Input("counts")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("group_ranges")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("entry_extent")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Attr("group_count")
            .AttrType(REQUIRED)
            .Int(0);
        this->Attr("entry_capacity")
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

OP_ADD(RobocasaBatchScanSlotBands);
}
