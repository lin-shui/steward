#include "register/tilingdata_base.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(RobocasaBatchRasterTilesLinearTilingData)
  TILING_DATA_FIELD_DEF(int32_t, tile_count);
  TILING_DATA_FIELD_DEF(int32_t, tiles_x);
  TILING_DATA_FIELD_DEF(int32_t, geometry_rows);
  TILING_DATA_FIELD_DEF(int32_t, span_rows);
  TILING_DATA_FIELD_DEF(int32_t, height);
  TILING_DATA_FIELD_DEF(int32_t, width);
  TILING_DATA_FIELD_DEF(int32_t, range_elements);
  TILING_DATA_FIELD_DEF(int32_t, pixel_pitch);
  TILING_DATA_FIELD_DEF(int32_t, views);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(RobocasaBatchRasterTilesLinear, RobocasaBatchRasterTilesLinearTilingData)
}
