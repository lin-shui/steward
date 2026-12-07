#include "register/tilingdata_base.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(RobocasaBatchCompactProjectedSlotsTilingData)
  TILING_DATA_FIELD_DEF(int32_t, scratch_capacity);
  TILING_DATA_FIELD_DEF(int32_t, group_count);
  TILING_DATA_FIELD_DEF(int32_t, slot_capacity);
  TILING_DATA_FIELD_DEF(int32_t, views);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(RobocasaBatchCompactProjectedSlots, RobocasaBatchCompactProjectedSlotsTilingData)
}
