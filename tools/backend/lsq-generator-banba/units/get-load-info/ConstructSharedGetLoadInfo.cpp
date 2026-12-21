#include "BanbaDialect.h"
#include "BanbaSugar.h"

using namespace banba;

void shared::GetLoadInfoOp::constructRegion() {
  BanbaSugarScope scope(getOperation());

  setModComment(getOperation(), ModComment);

  BanbaValue ldQHead = getLdQHead();
  BanbaValue ldQIsAllocated = getLdQIsAllocated();
  BanbaValue ldQPortIdx = getLdQPortIdx();
  BanbaValue ldPortAddr = getLdPortAddr();
  BanbaValue ldPortAddrValid = getLdPortAddrValid();

  BanbaSugar::comment(
      {"As we wish to issue the load entry at the head of the load queue,",
       "we need its address.", "The address is not stored in the LSQ,",
       "and must be taken from the load port.",
       "We therefore need to get the load port",
       "from the load entry at the head of the load queue."});

  BanbaValue portIdxToLoad =
      BanbaSugar::createNamedWire(ldQPortIdx[ldQHead], "port_idx_to_load");

  drivePortIdxToLoad(portIdxToLoad);
  driveLdIsAllocated(ldQIsAllocated[ldQHead]);
  driveLdAddr(ldPortAddr[portIdxToLoad]);
  driveLdAddrValid(ldPortAddrValid[portIdxToLoad]);
}
