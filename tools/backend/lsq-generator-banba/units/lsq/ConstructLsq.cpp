#include "BanbaDialect.h"
#include "BanbaSugar.h"

using namespace banba;

void LsqOp::constructRegion() {
  BanbaSugarScope scope(getOperation());

  setSvFileSuffix(getOperation(), "lsq");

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

  shared::GetStoreInfoOp getStoreInfo =
      BanbaSugar::createOpFromConfig<shared::GetStoreInfoOp>();

  shared::OlderLoadCheckOp olderLoadCheck =
      BanbaSugar::createOpFromConfig<shared::OlderLoadCheckOp>();

  shared::StoreIssueOp storeIssue =
      BanbaSugar::createOpFromConfig<shared::StoreIssueOp>();

  shared::StoreDataReadyOp storeDataReady =
      BanbaSugar::createOpFromConfig<shared::StoreDataReadyOp>();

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

  BanbaValue stQIssue =
      BanbaSugar::createNamedWire(storeQueue.getStQIssue(), "st_q_issue");

  BanbaValue stQPortIdx =
      BanbaSugar::createNamedWire(storeQueue.getStQPortIdx(), "st_q_port_idx");

  BanbaValue stQAddr =
      BanbaSugar::createNamedWire(storeQueue.getStQAddr(), "st_q_addr");

  BanbaValue storeIsOlder = BanbaSugar::createNamedWire(
      orderMatrix.getStoreIsOlder(), "store_is_older");

  BanbaValue ldQIsAllocated = BanbaSugar::createNamedWire(
      loadQueue.getLdQIsAllocated(), "ld_q_is_allocated");

  BanbaValue stAddr =
      BanbaSugar::createNamedWire(getStoreInfo.getStAddr(), "st_addr");

  BanbaValue ldQEmpty =
      BanbaSugar::createNamedWire(loadQueue.getLdQEmpty(), "ld_q_empty");

  BanbaValue stQEmpty =
      BanbaSugar::createNamedWire(storeQueue.getStQEmpty(), "st_q_empty");

  groupAllocator.driveClk(getClk());
  groupAllocator.driveRst(getRst());
  groupAllocator.driveGroupInitValid(getGroupInitValid());
  groupAllocator.driveLdQTail(
      BanbaSugar::createNamedWire(loadQueue.getLdQTail(), "ld_q_tail"));
  groupAllocator.driveLdQHead(ldQHead);
  groupAllocator.driveLdQEmpty(ldQEmpty);
  groupAllocator.driveStQTail(
      BanbaSugar::createNamedWire(storeQueue.getStQTail(), "st_q_tail"));
  groupAllocator.driveStQHead(
      BanbaSugar::createNamedWire(storeQueue.getStQHead(), "st_q_head"));
  groupAllocator.driveStQEmpty(stQEmpty);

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
  storeQueue.driveStIssueTransfer(BanbaSugar::createNamedWire(
      storeIssue.getStIssueTransfer(), "st_issue_transfer"));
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
  stAddrDispatcher.driveEntryPortIdx(stQPortIdx);

  dependencyCheck.driveLdQHead(ldQHead);
  dependencyCheck.driveLdAddr(ldAddr);
  dependencyCheck.driveStQIsAllocated(stQIsAllocated);
  dependencyCheck.driveStQAddrValid(stQAddrValid);
  dependencyCheck.driveStQAddr(stQAddr);
  dependencyCheck.driveStoreIsOlder(storeIsOlder);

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
  loadIssue.driveLdAddr(ldAddr);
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
  getLoadInfo.driveLdQIsAllocated(ldQIsAllocated);
  getLoadInfo.driveLdQPortIdx(
      BanbaSugar::createNamedWire(loadQueue.getLdQPortIdx(), "ld_q_port_idx"));
  getLoadInfo.driveLdPortAddr(getLdPortAddr());
  getLoadInfo.driveLdPortAddrValid(getLdPortAddrValid());

  loadAddrReady.driveLdIssueTransfer(ldIssueTransfer);
  loadAddrReady.drivePortIdxToLoad(portIdxToLoad);

  getStoreInfo.driveStQIssue(stQIssue);
  getStoreInfo.driveStQPortIdx(stQPortIdx);
  getStoreInfo.driveStQIsAllocated(stQIsAllocated);
  getStoreInfo.driveStQAddrValid(stQAddrValid);
  getStoreInfo.driveStQAddr(stQAddr);
  getStoreInfo.driveStPortData(getStPortData());
  getStoreInfo.driveStPortDataValid(getStPortDataValid());

  olderLoadCheck.driveStQIssue(stQIssue);
  olderLoadCheck.driveLdQIsAllocated(ldQIsAllocated);
  olderLoadCheck.driveStoreIsOlder(storeIsOlder);

  storeIssue.driveStIsAllocated(BanbaSugar::createNamedWire(
      getStoreInfo.getStIsAllocated(), "st_is_allocated"));
  storeIssue.driveStAddrValid(BanbaSugar::createNamedWire(
      getStoreInfo.getStAddrValid(), "st_addr_valid"));
  storeIssue.driveDataToStoreValid(BanbaSugar::createNamedWire(
      getStoreInfo.getDataToStoreValid(), "data_to_store_valid"));
  storeIssue.driveNoOlderLd(BanbaSugar::createNamedWire(
      olderLoadCheck.getNoOlderLd(), "no_older_ld"));
  storeIssue.driveStAddr(stAddr);
  storeIssue.driveLdOutstanding(BanbaSugar::createNamedWire(
      loadIssue.getLdOutstanding(), "ld_outstanding"));
  storeIssue.driveOutstandingLdAddr(BanbaSugar::createNamedWire(
      loadIssue.getOutstandingLdAddr(), "outstanding_ld_addr"));
  storeIssue.driveNoStoreToIssue(BanbaSugar::createNamedWire(
      storeQueue.getNoStoreToIssue(), "no_store_to_issue"));
  storeIssue.driveWrReqReady(getWrReqReady());

  storeDataReady.drivePortIdxToStore(BanbaSugar::createNamedWire(
      getStoreInfo.getPortIdxToStore(), "port_idx_to_store"));
  storeDataReady.driveDataToStoreReady(BanbaSugar::createNamedWire(
      storeIssue.getDataToStoreReady(), "data_to_store_ready"));

  driveGroupInitReady(groupAllocator.getGroupInitReady());
  driveLdPortAddrReady(loadAddrReady.getLdPortAddrReady());
  driveLdPortData(loadReturn.getLdPortData());
  driveLdPortDataValid(loadReturn.getLdPortDataValid());
  driveStPortAddrReady(stAddrDispatcher.getPortReady());
  driveStPortDataReady(storeDataReady.getStPortDataReady());
  driveRdReqValid(loadIssue.getRdReqValid());
  driveRdReqId(loadIssue.getRdReqId());
  driveRdReqAddr(ldAddr);
  driveRdRespReady(BanbaValue(1, 1));
  driveWrReqValid(storeIssue.getWrReqValid());
  driveWrReqAddr(stAddr);
  driveWrReqData(getStoreInfo.getStData());
  driveWrRespReady(writeResponse.getWrRespReady());

  BanbaSugar::comment("The LSQ is empty when both queues are empty.");
  driveEmpty(ldQEmpty & stQEmpty);
}
