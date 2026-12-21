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

  shared::StAddrDispatcherOp stAddrDispatcher =
      BanbaSugar::createOpFromConfig<shared::StAddrDispatcherOp>();

  shared::DependencyCheckOp dependencyCheck =
      BanbaSugar::createOpFromConfig<shared::DependencyCheckOp>();

  shared::WriteResponseOp writeResponse =
      BanbaSugar::createOpFromConfig<shared::WriteResponseOp>();

  BanbaValue ldQAllocating = BanbaSugar::createNamedWire(
      groupAllocator.getLdQAllocating(), "ld_q_allocating");

  BanbaValue stQIsAllocated = BanbaSugar::createNamedWire(
      storeQueue.getStQIsAllocated(), "st_q_is_allocated");

  BanbaValue stQAddrValid = BanbaSugar::createNamedWire(
      storeQueue.getStQAddrValid(), "st_q_addr_valid");

  BanbaValue ldQHead =
      BanbaSugar::createNamedWire(loadQueue.getLdQHead(), "ld_q_head");

  BanbaValue stQHeadOneHot = BanbaSugar::createNamedWire(
      storeQueue.getStQHeadOneHot(), "st_q_head_one_hot");

  BanbaValue stQDeallocating = BanbaSugar::createNamedWire(
      writeResponse.getStQDeallocating(), "st_q_deallocating");

  groupAllocator.driveClk(getClk());
  groupAllocator.driveRst(getRst());
  groupAllocator.driveGroupInitValid(getGroupInitValid());
  groupAllocator.driveLdQTail(
      BanbaSugar::createNamedWire(loadQueue.getLdQTail(), "ld_q_tail"));
  groupAllocator.driveLdQHead(ldQHead);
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
  storeQueue.driveStQAddrWen(BanbaSugar::createNamedWire(
      stAddrDispatcher.getEntriesGettingPayload(), "st_q_addr_wen"));
  storeQueue.driveStQAddrIn(BanbaSugar::createNamedWire(
      stAddrDispatcher.getEntryPayload(), "st_q_addr_in"));
  storeQueue.driveStQDeallocating(stQDeallocating);

  orderMatrix.driveClk(getClk());
  orderMatrix.driveRst(getRst());
  orderMatrix.driveLdQAllocating(ldQAllocating);
  orderMatrix.driveStoreIsOlderGa(BanbaSugar::createNamedWire(
      groupAllocator.getStoreIsOlderGa(), "store_is_older_ga"));
  orderMatrix.driveStQIsAllocated(stQIsAllocated);
  orderMatrix.driveStQDeallocating(stQDeallocating);

  stAddrDispatcher.drivePortPayload(getStPortAddr());
  stAddrDispatcher.drivePortValid(getStPortAddrValid());
  stAddrDispatcher.driveEntryIsAllocated(stQIsAllocated);
  stAddrDispatcher.driveEntryPayloadValid(stQAddrValid);
  stAddrDispatcher.driveQueueHeadOneHot(stQHeadOneHot);
  stAddrDispatcher.driveEntryPortIdx(
      BanbaSugar::createNamedWire(storeQueue.getStQPortIdx(), "st_q_port_idx"));

  dependencyCheck.driveLdQIsAllocated(BanbaSugar::createNamedWire(
      loadQueue.getLdQIsAllocated(), "ld_q_is_allocated"));
  dependencyCheck.driveLdQHead(ldQHead);
  dependencyCheck.driveLdQPortIdx(
      BanbaSugar::createNamedWire(loadQueue.getLdQPortIdx(), "ld_q_port_idx"));
  dependencyCheck.driveLdPortAddr(getLdPortAddr());
  dependencyCheck.driveLdPortAddrValid(getLdPortAddrValid());
  dependencyCheck.driveStQIsAllocated(stQIsAllocated);
  dependencyCheck.driveStQAddrValid(stQAddrValid);
  dependencyCheck.driveStQAddr(
      BanbaSugar::createNamedWire(storeQueue.getStQAddr(), "st_q_addr"));
  dependencyCheck.driveStoreIsOlder(BanbaSugar::createNamedWire(
      orderMatrix.getStoreIsOlder(), "store_is_older"));

  writeResponse.driveWrRespValid(getWrRespValid());
  writeResponse.driveStQHeadOneHot(stQHeadOneHot);

  driveGroupInitReady(groupAllocator.getGroupInitReady());
  driveStPortAddrReady(stAddrDispatcher.getPortReady());
  driveWrRespReady(writeResponse.getWrRespReady());
}
