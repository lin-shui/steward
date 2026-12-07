#include "register/tilingdata_base.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(RobocasaBatchCountTileSpansTilingData)
  TILING_DATA_FIELD_DEF(int32_t, entry_capacity);
  TILING_DATA_FIELD_DEF(int32_t, index_blocks);
  TILING_DATA_FIELD_DEF(int32_t, tiles_x);
  TILING_DATA_FIELD_DEF(int32_t, tiles_y);
  TILING_DATA_FIELD_DEF(int32_t, row_pitch);
  TILING_DATA_FIELD_DEF(int32_t, count_pitch);
  TILING_DATA_FIELD_DEF(int32_t, views);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(RobocasaBatchCountTileSpans, RobocasaBatchCountTileSpansTilingData)
}
