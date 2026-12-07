#include "robocasa_batch_lod_sample_tiling.h"
#include "register/op_def_registry.h"
#include "tiling/tiling_api.h"
#include <algorithm>
#include <cstdint>

namespace optiling {
static ge::graphStatus TilingFunc(gert::TilingContext* context)
{
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    uint32_t coreNum = ascendcPlatform.GetCoreNumAiv();
    RobocasaBatchLodSampleTilingData tiling;
    auto attrs = context->GetAttrs();
    const int32_t pixels = (int32_t)*attrs->GetAttrPointer<int64_t>(0);
    tiling.set_pixels(pixels);
    const int32_t pitch = (int32_t)*attrs->GetAttrPointer<int64_t>(1);
    tiling.set_pitch(pitch);
    const int32_t blocks = (int32_t)*attrs->GetAttrPointer<int64_t>(2);
    tiling.set_blocks(blocks);
    const int32_t mip_elements = (int32_t)*attrs->GetAttrPointer<int64_t>(3);
    tiling.set_mip_elements(mip_elements);
    const int32_t slot_count = (int32_t)*attrs->GetAttrPointer<int64_t>(4);
    tiling.set_slot_count(slot_count);
    const int32_t mip_stride = (int32_t)*attrs->GetAttrPointer<int64_t>(5);
    tiling.set_mip_stride(mip_stride);
    const int64_t texture_elements = (int64_t)*attrs->GetAttrPointer<int64_t>(6);
    tiling.set_texture_elements(texture_elements);
    const int32_t rgb_elements = (int32_t)*attrs->GetAttrPointer<int64_t>(7);
    tiling.set_rgb_elements(rgb_elements);
    const int32_t rgb_pitch = (int32_t)*attrs->GetAttrPointer<int64_t>(8);
    tiling.set_rgb_pitch(rgb_pitch);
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
    const int32_t pixels = (int32_t)*attrs->GetAttrPointer<int64_t>(0);
    (void)pixels;
    const int32_t pitch = (int32_t)*attrs->GetAttrPointer<int64_t>(1);
    (void)pitch;
    const int32_t blocks = (int32_t)*attrs->GetAttrPointer<int64_t>(2);
    (void)blocks;
    const int32_t mip_elements = (int32_t)*attrs->GetAttrPointer<int64_t>(3);
    (void)mip_elements;
    const int32_t slot_count = (int32_t)*attrs->GetAttrPointer<int64_t>(4);
    (void)slot_count;
    const int32_t mip_stride = (int32_t)*attrs->GetAttrPointer<int64_t>(5);
    (void)mip_stride;
    const int64_t texture_elements = (int64_t)*attrs->GetAttrPointer<int64_t>(6);
    (void)texture_elements;
    const int32_t rgb_elements = (int32_t)*attrs->GetAttrPointer<int64_t>(7);
    (void)rgb_elements;
    const int32_t rgb_pitch = (int32_t)*attrs->GetAttrPointer<int64_t>(8);
    (void)rgb_pitch;
    const int32_t views = (int32_t)*attrs->GetAttrPointer<int64_t>(9);
    (void)views;
    gert::Shape* rgb_shape = context->GetOutputShape(0);
    rgb_shape->SetDimNum(0);
    rgb_shape->AppendDim(views);
    rgb_shape->AppendDim(rgb_pitch);
    gert::Shape* status_shape = context->GetOutputShape(1);
    status_shape->SetDimNum(0);
    status_shape->AppendDim(views);
    status_shape->AppendDim(blocks);
    status_shape->AppendDim(8);
    return GRAPH_SUCCESS;
}

static ge::graphStatus InferDataType(gert::InferDataTypeContext* context)
{
    context->SetOutputDataType(0, ge::DT_UINT8);
    context->SetOutputDataType(1, ge::DT_INT32);
    return GRAPH_SUCCESS;
}
}

namespace ops {
class RobocasaBatchLodSample : public OpDef {
public:
    explicit RobocasaBatchLodSample(const char* name) : OpDef(name)
    {
        this->Input("sf")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("si")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT64})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("mip_widths")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT64})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("mip_heights")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT64})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("mip_offsets")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT64})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("level_counts")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT64})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("atlas")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("rgb")
            .ParamType(REQUIRED)
            .DataType({ge::DT_UINT8})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("status")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Attr("pixels")
            .AttrType(REQUIRED)
            .Int(0);
        this->Attr("pitch")
            .AttrType(REQUIRED)
            .Int(0);
        this->Attr("blocks")
            .AttrType(REQUIRED)
            .Int(0);
        this->Attr("mip_elements")
            .AttrType(REQUIRED)
            .Int(0);
        this->Attr("slot_count")
            .AttrType(REQUIRED)
            .Int(0);
        this->Attr("mip_stride")
            .AttrType(REQUIRED)
            .Int(0);
        this->Attr("texture_elements")
            .AttrType(REQUIRED)
            .Int(0);
        this->Attr("rgb_elements")
            .AttrType(REQUIRED)
            .Int(0);
        this->Attr("rgb_pitch")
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

OP_ADD(RobocasaBatchLodSample);
}
