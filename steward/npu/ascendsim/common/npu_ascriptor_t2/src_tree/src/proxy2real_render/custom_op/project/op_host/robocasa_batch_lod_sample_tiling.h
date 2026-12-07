#include "register/tilingdata_base.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(RobocasaBatchLodSampleTilingData)
  TILING_DATA_FIELD_DEF(int32_t, pixels);
  TILING_DATA_FIELD_DEF(int32_t, pitch);
  TILING_DATA_FIELD_DEF(int32_t, blocks);
  TILING_DATA_FIELD_DEF(int32_t, mip_elements);
  TILING_DATA_FIELD_DEF(int32_t, slot_count);
  TILING_DATA_FIELD_DEF(int32_t, mip_stride);
  TILING_DATA_FIELD_DEF(int64_t, texture_elements);
  TILING_DATA_FIELD_DEF(int32_t, rgb_elements);
  TILING_DATA_FIELD_DEF(int32_t, rgb_pitch);
  TILING_DATA_FIELD_DEF(int32_t, views);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(RobocasaBatchLodSample, RobocasaBatchLodSampleTilingData)
}
