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

  shared::LoadIssueOp loadIssue =
      BanbaSugar::createOpFromConfig<shared::LoadIssueOp>();

  shared::LoadReturnOp loadReturn =
      BanbaSugar::createOpFromConfig<shared::LoadReturnOp>();

  shared::GetLoadInfoOp getLoadInfo =
      BanbaSugar::createOpFromConfig<shared::GetLoadInfoOp>();

  shared::LoadAddrReadyOp loadAddrReady =
      BanbaSugar::createOpFromConfig<shared::LoadAddrReadyOp>();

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

  BanbaValue ldAddr =
      BanbaSugar::createNamedWire(getLoadInfo.getLdAddr(), "ld_addr");

  BanbaValue ldIssueTransfer = BanbaSugar::createNamedWire(
      loadIssue.getLdIssueTransfer(), "ld_issue_transfer");

  BanbaValue portIdxToLoad = BanbaSugar::createNamedWire(
      getLoadInfo.getPortIdxToLoad(), "port_idx_to_load");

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
  loadQueue.driveLdIssueTransfer(ldIssueTransfer);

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

  dependencyCheck.driveLdQHead(ldQHead);
  dependencyCheck.driveLdAddr(ldAddr);
  dependencyCheck.driveStQIsAllocated(stQIsAllocated);
  dependencyCheck.driveStQAddrValid(stQAddrValid);
  dependencyCheck.driveStQAddr(
      BanbaSugar::createNamedWire(storeQueue.getStQAddr(), "st_q_addr"));
  dependencyCheck.driveStoreIsOlder(BanbaSugar::createNamedWire(
      orderMatrix.getStoreIsOlder(), "store_is_older"));

  writeResponse.driveWrRespValid(getWrRespValid());
  writeResponse.driveStQHeadOneHot(stQHeadOneHot);

  loadIssue.driveClk(getClk());
  loadIssue.driveRst(getRst());
  loadIssue.driveProvenNoRawViols(BanbaSugar::createNamedWire(
      dependencyCheck.getProvenNoRawViols(), "proven_no_raw_viols"));
  loadIssue.driveLdIsAllocated(BanbaSugar::createNamedWire(
      getLoadInfo.getLdIsAllocated(), "ld_is_allocated"));
  loadIssue.driveLdAddrValid(BanbaSugar::createNamedWire(
      getLoadInfo.getLdAddrValid(), "ld_addr_valid"));
  loadIssue.drivePortIdxToLoad(portIdxToLoad);
  loadIssue.drivePreventDropFifoEmpty(BanbaSugar::createNamedWire(
      loadReturn.getPreventDropFifoEmpty(), "prevent_drop_fifo_empty"));
  loadIssue.driveRdReqReady(getRdReqReady());
  loadIssue.driveRdRespValid(getRdRespValid());

  loadReturn.driveClk(getClk());
  loadReturn.driveRst(getRst());
  loadReturn.driveRdRespValid(getRdRespValid());
  loadReturn.driveRdRespId(getRdRespId());
  loadReturn.driveRdRespData(getRdRespData());
  loadReturn.driveLdPortDataReady(getLdPortDataReady());

  getLoadInfo.driveLdQHead(ldQHead);
  getLoadInfo.driveLdQIsAllocated(BanbaSugar::createNamedWire(
      loadQueue.getLdQIsAllocated(), "ld_q_is_allocated"));
  getLoadInfo.driveLdQPortIdx(
      BanbaSugar::createNamedWire(loadQueue.getLdQPortIdx(), "ld_q_port_idx"));
  getLoadInfo.driveLdPortAddr(getLdPortAddr());
  getLoadInfo.driveLdPortAddrValid(getLdPortAddrValid());

  loadAddrReady.driveLdIssueTransfer(ldIssueTransfer);
  loadAddrReady.drivePortIdxToLoad(portIdxToLoad);

  driveGroupInitReady(groupAllocator.getGroupInitReady());
  driveLdPortAddrReady(loadAddrReady.getLdPortAddrReady());
  driveLdPortData(loadReturn.getLdPortData());
  driveLdPortDataValid(loadReturn.getLdPortDataValid());
  driveStPortAddrReady(stAddrDispatcher.getPortReady());
  driveRdReqValid(loadIssue.getRdReqValid());
  driveRdReqId(loadIssue.getRdReqId());
  driveRdReqAddr(ldAddr);
  driveRdRespReady(BanbaValue(1, 1));
  driveWrRespReady(writeResponse.getWrRespReady());
}
