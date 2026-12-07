#include "register/tilingdata_base.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(RobocasaBatchCullChunksTilingData)
  TILING_DATA_FIELD_DEF(int32_t, chunk_count);
  TILING_DATA_FIELD_DEF(int32_t, pose_count);
  TILING_DATA_FIELD_DEF(int32_t, group_count);
  TILING_DATA_FIELD_DEF(int32_t, views);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(RobocasaBatchCullChunks, RobocasaBatchCullChunksTilingData)
}
