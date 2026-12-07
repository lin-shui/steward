#include "robocasa_batch_scan_tile_packets_tiling.h"
#include "register/op_def_registry.h"
#include "tiling/tiling_api.h"
#include <algorithm>
#include <cstdint>

namespace optiling {
static ge::graphStatus TilingFunc(gert::TilingContext* context)
{
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    uint32_t coreNum = ascendcPlatform.GetCoreNumAiv();
    RobocasaBatchScanTilePacketsTilingData tiling;
    auto attrs = context->GetAttrs();
    const int32_t tiles_x = (int32_t)*attrs->GetAttrPointer<int64_t>(0);
    tiling.set_tiles_x(tiles_x);
    const int32_t tiles_y = (int32_t)*attrs->GetAttrPointer<int64_t>(1);
    tiling.set_tiles_y(tiles_y);
    const int32_t count_pitch = (int32_t)*attrs->GetAttrPointer<int64_t>(2);
    tiling.set_count_pitch(count_pitch);
    const int32_t range_elements = (int32_t)*attrs->GetAttrPointer<int64_t>(3);
    tiling.set_range_elements(range_elements);
    const int32_t packet_capacity = (int32_t)*attrs->GetAttrPointer<int64_t>(4);
    tiling.set_packet_capacity(packet_capacity);
    const int32_t views = (int32_t)*attrs->GetAttrPointer<int64_t>(5);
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
    const int32_t tiles_x = (int32_t)*attrs->GetAttrPointer<int64_t>(0);
    (void)tiles_x;
    const int32_t tiles_y = (int32_t)*attrs->GetAttrPointer<int64_t>(1);
    (void)tiles_y;
    const int32_t count_pitch = (int32_t)*attrs->GetAttrPointer<int64_t>(2);
    (void)count_pitch;
    const int32_t range_elements = (int32_t)*attrs->GetAttrPointer<int64_t>(3);
    (void)range_elements;
    const int32_t packet_capacity = (int32_t)*attrs->GetAttrPointer<int64_t>(4);
    (void)packet_capacity;
    const int32_t views = (int32_t)*attrs->GetAttrPointer<int64_t>(5);
    (void)views;
    gert::Shape* ranges_flat_shape = context->GetOutputShape(0);
    ranges_flat_shape->SetDimNum(0);
    ranges_flat_shape->AppendDim(views);
    ranges_flat_shape->AppendDim(1);
    ranges_flat_shape->AppendDim(range_elements);
    gert::Shape* status_shape = context->GetOutputShape(1);
    status_shape->SetDimNum(0);
    status_shape->AppendDim(views);
    status_shape->AppendDim(1);
    status_shape->AppendDim(8);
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
class RobocasaBatchScanTilePackets : public OpDef {
public:
    explicit RobocasaBatchScanTilePackets(const char* name) : OpDef(name)
    {
        this->Input("counts")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("ranges_flat")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("status")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Attr("tiles_x")
            .AttrType(REQUIRED)
            .Int(0);
        this->Attr("tiles_y")
            .AttrType(REQUIRED)
            .Int(0);
        this->Attr("count_pitch")
            .AttrType(REQUIRED)
            .Int(0);
        this->Attr("range_elements")
            .AttrType(REQUIRED)
            .Int(0);
        this->Attr("packet_capacity")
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

OP_ADD(RobocasaBatchScanTilePackets);
}
