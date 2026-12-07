#include "register/tilingdata_base.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(RobocasaBatchPackTileSpansTilingData)
  TILING_DATA_FIELD_DEF(int32_t, entry_capacity);
  TILING_DATA_FIELD_DEF(int32_t, slot_capacity);
  TILING_DATA_FIELD_DEF(int32_t, index_blocks);
  TILING_DATA_FIELD_DEF(int32_t, row_pitch);
  TILING_DATA_FIELD_DEF(int32_t, tiles_x);
  TILING_DATA_FIELD_DEF(int32_t, tile_count);
  TILING_DATA_FIELD_DEF(int32_t, geometry_rows);
  TILING_DATA_FIELD_DEF(int32_t, span_rows);
  TILING_DATA_FIELD_DEF(int32_t, range_elements);
  TILING_DATA_FIELD_DEF(int32_t, views);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(RobocasaBatchPackTileSpans, RobocasaBatchPackTileSpansTilingData)
}
