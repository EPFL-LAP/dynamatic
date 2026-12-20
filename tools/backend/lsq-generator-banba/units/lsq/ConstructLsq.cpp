#include "BanbaDialect.h"
#include "BanbaSugar.h"

using namespace banba;

void LsqOp::constructRegion() {
  BanbaSugarScope scope(getOperation());

  shared::GroupAllocatorOp groupAllocator =
      BanbaSugar::createOpFromConfig<shared::GroupAllocatorOp>();

  shared::LoadQueueOp loadQueue =
      BanbaSugar::createOpFromConfig<shared::LoadQueueOp>();

  shared::StoreQueueOp storeQueue =
      BanbaSugar::createOpFromConfig<shared::StoreQueueOp>();

  shared::OrderMatrixOp orderMatrix =
      BanbaSugar::createOpFromConfig<shared::OrderMatrixOp>();

  BanbaValue ldQAllocating = BanbaSugar::createNamedWire(
      groupAllocator.getLdQAllocating(), "ld_q_allocating");

  groupAllocator.driveClk(getClk());
  groupAllocator.driveRst(getRst());
  groupAllocator.driveGroupInitValid(getGroupInitValid());
  groupAllocator.driveLdQTail(
      BanbaSugar::createNamedWire(loadQueue.getLdQTail(), "ld_q_tail"));
  groupAllocator.driveLdQHead(
      BanbaSugar::createNamedWire(loadQueue.getLdQHead(), "ld_q_head"));
  groupAllocator.driveLdQEmpty(
      BanbaSugar::createNamedWire(loadQueue.getLdQEmpty(), "ld_q_empty"));
  groupAllocator.driveStQTail(
      BanbaSugar::createNamedWire(storeQueue.getStQTail(), "st_q_tail"));
  groupAllocator.driveStQHead(
      BanbaSugar::createNamedWire(storeQueue.getStQHead(), "st_q_head"));
  groupAllocator.driveStQEmpty(
      BanbaSugar::createNamedWire(storeQueue.getStQEmpty(), "st_q_empty"));

  loadQueue.driveClk(getClk());
  loadQueue.driveRst(getRst());
  loadQueue.driveLdQAllocating(ldQAllocating);
  loadQueue.driveNumLoads(
      BanbaSugar::createNamedWire(groupAllocator.getNumLoads(), "num_loads"));
  loadQueue.driveLdQPortIdxGa(BanbaSugar::createNamedWire(
      groupAllocator.getLdQPortIdx(), "ld_q_port_idx_ga"));

  storeQueue.driveClk(getClk());
  storeQueue.driveRst(getRst());
  storeQueue.driveStQAllocating(BanbaSugar::createNamedWire(
      groupAllocator.getStQAllocating(), "st_q_allocating"));
  storeQueue.driveNumStores(
      BanbaSugar::createNamedWire(groupAllocator.getNumStores(), "num_stores"));
  storeQueue.driveStQPortIdxGa(BanbaSugar::createNamedWire(
      groupAllocator.getStQPortIdx(), "st_q_port_idx_ga"));
  storeQueue.driveWrRespValid(getWrRespValid());

  orderMatrix.driveClk(getClk());
  orderMatrix.driveRst(getRst());
  orderMatrix.driveLdQAllocating(ldQAllocating);
  orderMatrix.driveStoreIsOlderGa(BanbaSugar::createNamedWire(
      groupAllocator.getStoreIsOlderGa(), "store_is_older_ga"));
  orderMatrix.driveStQIsAllocated(BanbaSugar::createNamedWire(
      storeQueue.getStQIsAllocated(), "st_q_is_allocated"));

  driveGroupInitReady(groupAllocator.getGroupInitReady());
}
