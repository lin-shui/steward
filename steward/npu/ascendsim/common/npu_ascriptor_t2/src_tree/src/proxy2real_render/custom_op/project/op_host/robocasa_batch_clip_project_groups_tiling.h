#include "register/tilingdata_base.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(RobocasaBatchClipProjectGroupsTilingData)
  TILING_DATA_FIELD_DEF(int32_t, chunk_capacity);
  TILING_DATA_FIELD_DEF(int32_t, face_capacity);
  TILING_DATA_FIELD_DEF(int32_t, vertex_count);
  TILING_DATA_FIELD_DEF(int32_t, attribute_capacity);
  TILING_DATA_FIELD_DEF(int32_t, scratch_capacity);
  TILING_DATA_FIELD_DEF(int32_t, group_count);
  TILING_DATA_FIELD_DEF(int32_t, face_base);
  TILING_DATA_FIELD_DEF(int32_t, triangle_count);
  TILING_DATA_FIELD_DEF(int32_t, triangle_base);
  TILING_DATA_FIELD_DEF(int32_t, attribute_base);
  TILING_DATA_FIELD_DEF(int32_t, vertex_pitch);
  TILING_DATA_FIELD_DEF(int32_t, views);
  TILING_DATA_FIELD_DEF(int32_t, exempt_views);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(RobocasaBatchClipProjectGroups, RobocasaBatchClipProjectGroupsTilingData)
}
