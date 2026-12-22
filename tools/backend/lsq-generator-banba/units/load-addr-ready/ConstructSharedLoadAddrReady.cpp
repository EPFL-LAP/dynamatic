#include "BanbaDialect.h"
#include "BanbaSugar.h"

using namespace banba;

void shared::LoadAddrReadyOp::constructRegion() {
  BanbaSugarScope scope(getOperation());

  setModComment(getOperation(), ModComment);

  KernelConfigAttr kernelConfig = BanbaSugarScope::getKernelConfig();
  unsigned ldPortIdxWidth = kernelConfig.getLdPortIdxWidth();
  unsigned numLdPorts = kernelConfig.getNumLdPorts();

  BanbaValue ldIssueTransfer = getLdIssueTransfer();
  BanbaValue portIdxToLoad = getPortIdxToLoad();

  SmallVector<Value> ldPortAddrReadyBits;
  for (unsigned i = 0; i < numLdPorts; ++i) {
    BanbaValue loadIsFromThisPort =
        portIdxToLoad == BanbaValue(i, ldPortIdxWidth);

    ldPortAddrReadyBits.push_back(ldIssueTransfer & loadIsFromThisPort);
  }

  driveLdPortAddrReady(BanbaSugar::concatToInt(ldPortAddrReadyBits));
}
