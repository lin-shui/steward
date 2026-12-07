#include "register/tilingdata_base.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(RobocasaBatchCollectFrameStatusTilingData)
  TILING_DATA_FIELD_DEF(int32_t, groups);
  TILING_DATA_FIELD_DEF(int32_t, views);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(RobocasaBatchCollectFrameStatus, RobocasaBatchCollectFrameStatusTilingData)
}
