#include "robo_twin_batch_raster_tiles_linear_tiling.h"
#include "register/op_def_registry.h"
#include "tiling/tiling_api.h"
#include <algorithm>
#include <cstdint>

namespace optiling {
static ge::graphStatus TilingFunc(gert::TilingContext* context)
{
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    uint32_t coreNum = ascendcPlatform.GetCoreNumAiv();
    RoboTwinBatchRasterTilesLinearTilingData tiling;
    auto attrs = context->GetAttrs();
    const int32_t tile_count = (int32_t)*attrs->GetAttrPointer<int64_t>(0);
    tiling.set_tile_count(tile_count);
    const int32_t tiles_x = (int32_t)*attrs->GetAttrPointer<int64_t>(1);
    tiling.set_tiles_x(tiles_x);
    const int32_t geometry_rows = (int32_t)*attrs->GetAttrPointer<int64_t>(2);
    tiling.set_geometry_rows(geometry_rows);
    const int32_t span_rows = (int32_t)*attrs->GetAttrPointer<int64_t>(3);
    tiling.set_span_rows(span_rows);
    const int32_t height = (int32_t)*attrs->GetAttrPointer<int64_t>(4);
    tiling.set_height(height);
    const int32_t width = (int32_t)*attrs->GetAttrPointer<int64_t>(5);
    tiling.set_width(width);
    const int32_t range_elements = (int32_t)*attrs->GetAttrPointer<int64_t>(6);
    tiling.set_range_elements(range_elements);
    const int32_t pixel_pitch = (int32_t)*attrs->GetAttrPointer<int64_t>(7);
    tiling.set_pixel_pitch(pixel_pitch);
    const int32_t views = (int32_t)*attrs->GetAttrPointer<int64_t>(8);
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
    const int32_t tile_count = (int32_t)*attrs->GetAttrPointer<int64_t>(0);
    (void)tile_count;
    const int32_t tiles_x = (int32_t)*attrs->GetAttrPointer<int64_t>(1);
    (void)tiles_x;
    const int32_t geometry_rows = (int32_t)*attrs->GetAttrPointer<int64_t>(2);
    (void)geometry_rows;
    const int32_t span_rows = (int32_t)*attrs->GetAttrPointer<int64_t>(3);
    (void)span_rows;
    const int32_t height = (int32_t)*attrs->GetAttrPointer<int64_t>(4);
    (void)height;
    const int32_t width = (int32_t)*attrs->GetAttrPointer<int64_t>(5);
    (void)width;
    const int32_t range_elements = (int32_t)*attrs->GetAttrPointer<int64_t>(6);
    (void)range_elements;
    const int32_t pixel_pitch = (int32_t)*attrs->GetAttrPointer<int64_t>(7);
    (void)pixel_pitch;
    const int32_t views = (int32_t)*attrs->GetAttrPointer<int64_t>(8);
    (void)views;
    gert::Shape* depth_bits_shape = context->GetOutputShape(0);
    depth_bits_shape->SetDimNum(0);
    depth_bits_shape->AppendDim(views);
    depth_bits_shape->AppendDim(pixel_pitch);
    gert::Shape* triangle_shape = context->GetOutputShape(1);
    triangle_shape->SetDimNum(0);
    triangle_shape->AppendDim(views);
    triangle_shape->AppendDim(pixel_pitch);
    return GRAPH_SUCCESS;
}

static ge::graphStatus InferDataType(gert::InferDataTypeContext* context)
{
    context->SetOutputDataType(0, ge::DT_INT64);
    context->SetOutputDataType(1, ge::DT_INT32);
    return GRAPH_SUCCESS;
}
}

namespace ops {
class RoboTwinBatchRasterTilesLinear : public OpDef {
public:
    explicit RoboTwinBatchRasterTilesLinear(const char* name) : OpDef(name)
    {
        this->Input("ranges_flat")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("geometry")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("span_meta")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("depth_bits")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT64})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("triangle")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Attr("tile_count")
            .AttrType(REQUIRED)
            .Int(0);
        this->Attr("tiles_x")
            .AttrType(REQUIRED)
            .Int(0);
        this->Attr("geometry_rows")
            .AttrType(REQUIRED)
            .Int(0);
        this->Attr("span_rows")
            .AttrType(REQUIRED)
            .Int(0);
        this->Attr("height")
            .AttrType(REQUIRED)
            .Int(0);
        this->Attr("width")
            .AttrType(REQUIRED)
            .Int(0);
        this->Attr("range_elements")
            .AttrType(REQUIRED)
            .Int(0);
        this->Attr("pixel_pitch")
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

OP_ADD(RoboTwinBatchRasterTilesLinear);
}
