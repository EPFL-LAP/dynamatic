#include "BanbaDialect.h"
#include "BanbaSugar.h"

using namespace banba;

void LsqOp::constructRegion() {
  BanbaSugarScope scope(getOperation());

  shared::GroupAllocatorOp groupAllocator =
      BanbaSugar::createOpFromConfig<shared::GroupAllocatorOp>();

  groupAllocator.driveClk(getClk());
  groupAllocator.driveRst(getRst());
  groupAllocator.driveGroupInitValid(getGroupInitValid());

  driveGroupInitReady(groupAllocator.getGroupInitReady());
}
