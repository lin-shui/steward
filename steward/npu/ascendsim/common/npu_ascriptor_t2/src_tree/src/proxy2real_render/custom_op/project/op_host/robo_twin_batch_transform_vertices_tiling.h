#include "register/tilingdata_base.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(RoboTwinBatchTransformVerticesTilingData)
  TILING_DATA_FIELD_DEF(int32_t, vertex_count);
  TILING_DATA_FIELD_DEF(int32_t, vertex_words);
  TILING_DATA_FIELD_DEF(int32_t, pose_count);
  TILING_DATA_FIELD_DEF(int32_t, vertex_pitch);
  TILING_DATA_FIELD_DEF(int32_t, views);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(RoboTwinBatchTransformVertices, RoboTwinBatchTransformVerticesTilingData)
}
