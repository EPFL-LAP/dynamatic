#include "BanbaDialect.h"
#include "BanbaSugar.h"

using namespace banba;

void shared::StoreDataReadyOp::constructRegion() {
  BanbaSugarScope scope(getOperation());

  setModComment(getOperation(), ModComment);

  KernelConfigAttr kernelConfig = BanbaSugarScope::getKernelConfig();
  unsigned stPortIdxWidth = kernelConfig.getStPortIdxWidth();
  unsigned numStPorts = kernelConfig.getNumStPorts();

  BanbaValue portIdxToStore = getPortIdxToStore();
  BanbaValue dataToStoreReady = getDataToStoreReady();

  SmallVector<Value> stPortDataReadyBits;
  for (unsigned i = 0; i < numStPorts; ++i) {
    BanbaValue storeIsFromThisPort =
        portIdxToStore == BanbaValue(i, stPortIdxWidth);

    stPortDataReadyBits.push_back(dataToStoreReady & storeIsFromThisPort);
  }

  driveStPortDataReady(BanbaSugar::concatToInt(stPortDataReadyBits));
}
