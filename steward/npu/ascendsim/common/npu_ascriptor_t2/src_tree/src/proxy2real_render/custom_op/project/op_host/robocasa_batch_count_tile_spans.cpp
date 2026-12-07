#include "robocasa_batch_count_tile_spans_tiling.h"
#include "register/op_def_registry.h"
#include "tiling/tiling_api.h"
#include <algorithm>
#include <cstdint>

namespace optiling {
static ge::graphStatus TilingFunc(gert::TilingContext* context)
{
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    uint32_t coreNum = ascendcPlatform.GetCoreNumAiv();
    RobocasaBatchCountTileSpansTilingData tiling;
    auto attrs = context->GetAttrs();
    const int32_t entry_capacity = (int32_t)*attrs->GetAttrPointer<int64_t>(0);
    tiling.set_entry_capacity(entry_capacity);
    const int32_t index_blocks = (int32_t)*attrs->GetAttrPointer<int64_t>(1);
    tiling.set_index_blocks(index_blocks);
    const int32_t tiles_x = (int32_t)*attrs->GetAttrPointer<int64_t>(2);
    tiling.set_tiles_x(tiles_x);
    const int32_t tiles_y = (int32_t)*attrs->GetAttrPointer<int64_t>(3);
    tiling.set_tiles_y(tiles_y);
    const int32_t row_pitch = (int32_t)*attrs->GetAttrPointer<int64_t>(4);
    tiling.set_row_pitch(row_pitch);
    const int32_t count_pitch = (int32_t)*attrs->GetAttrPointer<int64_t>(5);
    tiling.set_count_pitch(count_pitch);
    const int32_t views = (int32_t)*attrs->GetAttrPointer<int64_t>(6);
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
    const int32_t entry_capacity = (int32_t)*attrs->GetAttrPointer<int64_t>(0);
    (void)entry_capacity;
    const int32_t index_blocks = (int32_t)*attrs->GetAttrPointer<int64_t>(1);
    (void)index_blocks;
    const int32_t tiles_x = (int32_t)*attrs->GetAttrPointer<int64_t>(2);
    (void)tiles_x;
    const int32_t tiles_y = (int32_t)*attrs->GetAttrPointer<int64_t>(3);
    (void)tiles_y;
    const int32_t row_pitch = (int32_t)*attrs->GetAttrPointer<int64_t>(4);
    (void)row_pitch;
    const int32_t count_pitch = (int32_t)*attrs->GetAttrPointer<int64_t>(5);
    (void)count_pitch;
    const int32_t views = (int32_t)*attrs->GetAttrPointer<int64_t>(6);
    (void)views;
    gert::Shape* counts_shape = context->GetOutputShape(0);
    counts_shape->SetDimNum(0);
    counts_shape->AppendDim(views);
    counts_shape->AppendDim(tiles_y);
    counts_shape->AppendDim(count_pitch);
    return GRAPH_SUCCESS;
}

static ge::graphStatus InferDataType(gert::InferDataTypeContext* context)
{
    context->SetOutputDataType(0, ge::DT_INT32);
    return GRAPH_SUCCESS;
}
}

namespace ops {
class RobocasaBatchCountTileSpans : public OpDef {
public:
    explicit RobocasaBatchCountTileSpans(const char* name) : OpDef(name)
    {
        this->Input("entries")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("entry_extent")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("directory")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("entry_lanes")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("counts")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Attr("entry_capacity")
            .AttrType(REQUIRED)
            .Int(0);
        this->Attr("index_blocks")
            .AttrType(REQUIRED)
            .Int(0);
        this->Attr("tiles_x")
            .AttrType(REQUIRED)
            .Int(0);
        this->Attr("tiles_y")
            .AttrType(REQUIRED)
            .Int(0);
        this->Attr("row_pitch")
            .AttrType(REQUIRED)
            .Int(0);
        this->Attr("count_pitch")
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

OP_ADD(RobocasaBatchCountTileSpans);
}
