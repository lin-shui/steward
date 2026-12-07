#include "robocasa_batch_pack_tile_spans_tiling.h"
#include "register/op_def_registry.h"
#include "tiling/tiling_api.h"
#include <algorithm>
#include <cstdint>

namespace optiling {
static ge::graphStatus TilingFunc(gert::TilingContext* context)
{
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    uint32_t coreNum = ascendcPlatform.GetCoreNumAiv();
    RobocasaBatchPackTileSpansTilingData tiling;
    auto attrs = context->GetAttrs();
    const int32_t entry_capacity = (int32_t)*attrs->GetAttrPointer<int64_t>(0);
    tiling.set_entry_capacity(entry_capacity);
    const int32_t slot_capacity = (int32_t)*attrs->GetAttrPointer<int64_t>(1);
    tiling.set_slot_capacity(slot_capacity);
    const int32_t index_blocks = (int32_t)*attrs->GetAttrPointer<int64_t>(2);
    tiling.set_index_blocks(index_blocks);
    const int32_t row_pitch = (int32_t)*attrs->GetAttrPointer<int64_t>(3);
    tiling.set_row_pitch(row_pitch);
    const int32_t tiles_x = (int32_t)*attrs->GetAttrPointer<int64_t>(4);
    tiling.set_tiles_x(tiles_x);
    const int32_t tile_count = (int32_t)*attrs->GetAttrPointer<int64_t>(5);
    tiling.set_tile_count(tile_count);
    const int32_t geometry_rows = (int32_t)*attrs->GetAttrPointer<int64_t>(6);
    tiling.set_geometry_rows(geometry_rows);
    const int32_t span_rows = (int32_t)*attrs->GetAttrPointer<int64_t>(7);
    tiling.set_span_rows(span_rows);
    const int32_t range_elements = (int32_t)*attrs->GetAttrPointer<int64_t>(8);
    tiling.set_range_elements(range_elements);
    const int32_t views = (int32_t)*attrs->GetAttrPointer<int64_t>(9);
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
    const int32_t slot_capacity = (int32_t)*attrs->GetAttrPointer<int64_t>(1);
    (void)slot_capacity;
    const int32_t index_blocks = (int32_t)*attrs->GetAttrPointer<int64_t>(2);
    (void)index_blocks;
    const int32_t row_pitch = (int32_t)*attrs->GetAttrPointer<int64_t>(3);
    (void)row_pitch;
    const int32_t tiles_x = (int32_t)*attrs->GetAttrPointer<int64_t>(4);
    (void)tiles_x;
    const int32_t tile_count = (int32_t)*attrs->GetAttrPointer<int64_t>(5);
    (void)tile_count;
    const int32_t geometry_rows = (int32_t)*attrs->GetAttrPointer<int64_t>(6);
    (void)geometry_rows;
    const int32_t span_rows = (int32_t)*attrs->GetAttrPointer<int64_t>(7);
    (void)span_rows;
    const int32_t range_elements = (int32_t)*attrs->GetAttrPointer<int64_t>(8);
    (void)range_elements;
    const int32_t views = (int32_t)*attrs->GetAttrPointer<int64_t>(9);
    (void)views;
    gert::Shape* geometry_shape = context->GetOutputShape(0);
    geometry_shape->SetDimNum(0);
    geometry_shape->AppendDim(views);
    geometry_shape->AppendDim(geometry_rows);
    geometry_shape->AppendDim(8);
    gert::Shape* span_meta_shape = context->GetOutputShape(1);
    span_meta_shape->SetDimNum(0);
    span_meta_shape->AppendDim(views);
    span_meta_shape->AppendDim(span_rows);
    span_meta_shape->AppendDim(8);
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
class RobocasaBatchPackTileSpans : public OpDef {
public:
    explicit RobocasaBatchPackTileSpans(const char* name) : OpDef(name)
    {
        this->Input("entries")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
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
        this->Input("ranges_flat")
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
        this->Output("geometry")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("span_meta")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Attr("entry_capacity")
            .AttrType(REQUIRED)
            .Int(0);
        this->Attr("slot_capacity")
            .AttrType(REQUIRED)
            .Int(0);
        this->Attr("index_blocks")
            .AttrType(REQUIRED)
            .Int(0);
        this->Attr("row_pitch")
            .AttrType(REQUIRED)
            .Int(0);
        this->Attr("tiles_x")
            .AttrType(REQUIRED)
            .Int(0);
        this->Attr("tile_count")
            .AttrType(REQUIRED)
            .Int(0);
        this->Attr("geometry_rows")
            .AttrType(REQUIRED)
            .Int(0);
        this->Attr("span_rows")
            .AttrType(REQUIRED)
            .Int(0);
        this->Attr("range_elements")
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

OP_ADD(RobocasaBatchPackTileSpans);
}
