#include "register/tilingdata_base.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(RobocasaBatchPrepareShadingTilingData)
  TILING_DATA_FIELD_DEF(int32_t, pixels);
  TILING_DATA_FIELD_DEF(int32_t, vertex_count);
  TILING_DATA_FIELD_DEF(int32_t, face_count);
  TILING_DATA_FIELD_DEF(int32_t, attribute_count);
  TILING_DATA_FIELD_DEF(int32_t, texture_count);
  TILING_DATA_FIELD_DEF(int32_t, ray_count);
  TILING_DATA_FIELD_DEF(int32_t, pitch);
  TILING_DATA_FIELD_DEF(int32_t, blocks);
  TILING_DATA_FIELD_DEF(int32_t, width);
  TILING_DATA_FIELD_DEF(int32_t, triangle_count);
  TILING_DATA_FIELD_DEF(int32_t, triangle_base);
  TILING_DATA_FIELD_DEF(int32_t, face_base);
  TILING_DATA_FIELD_DEF(int32_t, attribute_base);
  TILING_DATA_FIELD_DEF(int32_t, pixel_pitch);
  TILING_DATA_FIELD_DEF(int32_t, vertex_pitch);
  TILING_DATA_FIELD_DEF(int32_t, views);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(RobocasaBatchPrepareShading, RobocasaBatchPrepareShadingTilingData)
}
