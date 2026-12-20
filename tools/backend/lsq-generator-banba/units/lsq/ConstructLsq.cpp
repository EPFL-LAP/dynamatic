#include "BanbaDialect.h"
#include "BanbaSugar.h"

using namespace banba;

void LsqOp::constructRegion() {
  BanbaSugarScope scope(getOperation());

  shared::GroupAllocatorOp groupAllocator =
      BanbaSugar::createOpFromConfig<shared::GroupAllocatorOp>();

  shared::LoadQueueOp loadQueue =
      BanbaSugar::createOpFromConfig<shared::LoadQueueOp>();

  groupAllocator.driveClk(getClk());
  groupAllocator.driveRst(getRst());
  groupAllocator.driveGroupInitValid(getGroupInitValid());
  groupAllocator.driveLdQTail(
      BanbaSugar::createNamedWire(loadQueue.getLdQTail(), "ld_q_tail"));
  groupAllocator.driveLdQHead(
      BanbaSugar::createNamedWire(loadQueue.getLdQHead(), "ld_q_head"));
  groupAllocator.driveLdQEmpty(
      BanbaSugar::createNamedWire(loadQueue.getLdQEmpty(), "ld_q_empty"));

  loadQueue.driveClk(getClk());
  loadQueue.driveRst(getRst());
  loadQueue.driveLdQAllocating(BanbaSugar::createNamedWire(
      groupAllocator.getLdQAllocating(), "ld_q_allocating"));
  loadQueue.driveNumLoads(
      BanbaSugar::createNamedWire(groupAllocator.getNumLoads(), "num_loads"));
  loadQueue.driveLdQPortIdxGa(BanbaSugar::createNamedWire(
      groupAllocator.getLdQPortIdx(), "ld_q_port_idx_ga"));

  driveGroupInitReady(groupAllocator.getGroupInitReady());
}
