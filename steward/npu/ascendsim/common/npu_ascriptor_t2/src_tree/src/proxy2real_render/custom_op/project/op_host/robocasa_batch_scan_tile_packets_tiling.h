#include "register/tilingdata_base.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(RobocasaBatchScanTilePacketsTilingData)
  TILING_DATA_FIELD_DEF(int32_t, tiles_x);
  TILING_DATA_FIELD_DEF(int32_t, tiles_y);
  TILING_DATA_FIELD_DEF(int32_t, count_pitch);
  TILING_DATA_FIELD_DEF(int32_t, range_elements);
  TILING_DATA_FIELD_DEF(int32_t, packet_capacity);
  TILING_DATA_FIELD_DEF(int32_t, views);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(RobocasaBatchScanTilePackets, RobocasaBatchScanTilePacketsTilingData)
}
