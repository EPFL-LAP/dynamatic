#include "BanbaDialect.h"
#include "BanbaSugar.h"

using namespace banba;

void shared::GetStoreInfoOp::constructRegion() {
  BanbaSugarScope scope(getOperation());

  setModComment(getOperation(), ModComment);

  BanbaValue stQIssue = getStQIssue();
  BanbaValue stQPortIdx = getStQPortIdx();
  BanbaValue stQIsAllocated = getStQIsAllocated();
  BanbaValue stQAddrValid = getStQAddrValid();
  BanbaValue stQAddr = getStQAddr();
  BanbaValue stPortData = getStPortData();
  BanbaValue stPortDataValid = getStPortDataValid();

  BanbaSugar::comment(
      {"The data of a store is not stored in the LSQ,",
       "and must be taken from the store port.",
       "We therefore need to get the store port index",
       "from the store entry at the issue pointer of the store queue."});

  BanbaValue portIdxToStore =
      BanbaSugar::createNamedWire(stQPortIdx[stQIssue], "port_idx_to_store");

  drivePortIdxToStore(portIdxToStore);
  driveStIsAllocated(stQIsAllocated[stQIssue]);
  driveStAddr(stQAddr[stQIssue]);
  driveStAddrValid(stQAddrValid[stQIssue]);
  driveStData(stPortData[portIdxToStore]);
  driveDataToStoreValid(stPortDataValid[portIdxToStore]);
}
