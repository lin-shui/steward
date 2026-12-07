#include "register/tilingdata_base.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(RobocasaBatchEmitRowSpansTilingData)
  TILING_DATA_FIELD_DEF(int32_t, slot_capacity);
  TILING_DATA_FIELD_DEF(int32_t, group_count);
  TILING_DATA_FIELD_DEF(int32_t, entry_capacity);
  TILING_DATA_FIELD_DEF(int32_t, max_side);
  TILING_DATA_FIELD_DEF(int32_t, views);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(RobocasaBatchEmitRowSpans, RobocasaBatchEmitRowSpansTilingData)
}
