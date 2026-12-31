#include "BanbaDialect.h"
#include "BanbaSugar.h"

using namespace banba;

void shared::StoreQueueOp::constructRegion() {
  BanbaSugarScope scope(getOperation());

  setModComment(getOperation(), ModComment);
  setSvFileSuffix(getOperation(), "queues");

  ArchConfigAttr archConfig = BanbaSugarScope::getArchConfig();
  KernelConfigAttr kernelConfig = BanbaSugarScope::getKernelConfig();

  unsigned stQDepth = archConfig.getStQDepth();
  unsigned stPointerWidth = archConfig.getStPointerWidth();
  unsigned addrWidth = kernelConfig.getAddrWidth();
  unsigned stPortIdxWidth = kernelConfig.getStPortIdxWidth();

  BanbaValue allocating = getStQAllocating();
  BanbaValue deallocating = getStQDeallocating();
  BanbaValue stIssueTransfer = getStIssueTransfer();
  BanbaValue wrRespValid = getWrRespValid();
  BanbaValue addrWen = getStQAddrWen();
  BanbaValue addrIn = getStQAddrIn();
  BanbaValue portIdxGa = getStQPortIdxGa();

  BanbaSugar::comment("---- Updating st_q_is_allocated ----");

  BanbaReg isAllocatedReg =
      BanbaSugar::createReg(getClk(),                // clk
                            getRst(),                // rst
                            BanbaValue(0, stQDepth), // resetValue
                            "st_q_is_allocated");    // name

  BanbaValue isAllocated = isAllocatedReg.getValue();

  isAllocatedReg.driveNext(allocating | (isAllocated & ~deallocating));

  BanbaSugar::comment("---- Finished updating st_q_is_allocated ----");

  BanbaSugar::comment("---- Updating st_q_tail ----");

  BanbaReg tailReg =
      BanbaSugar::createReg(getClk(),                      // clk
                            getRst(),                      // rst
                            BanbaValue(0, stPointerWidth), // resetValue
                            "st_q_tail");                  // name

  BanbaValue tail = tailReg.getValue();

  BanbaValue numStores = BanbaSugar::trunc(getNumStores(), stPointerWidth);

  if (llvm::isPowerOf2_32(stQDepth)) {
    BanbaSugar::comment(
        {"The depth is a power of two,",
         "so num_stores has one more bit than a pointer,",
         "to hold the depth itself.",
         "Advancing by the depth is advancing by 0,",
         "so the highest bit of num_stores is dropped before the addition."});
  }

  WrapAddOp tailWrapAdd = BanbaSugar::createOp<WrapAddOp>(tail,      // a
                                                          numStores, // b
                                                          stQDepth); // modulo

  tailReg.driveNext(tailWrapAdd.getSum());

  BanbaSugar::comment("---- Finished updating st_q_tail ----");

  BanbaSugar::comment("---- Updating st_q_head ----");

  BanbaReg headReg =
      BanbaSugar::createReg(getClk(),                      // clk
                            getRst(),                      // rst
                            BanbaValue(0, stPointerWidth), // resetValue
                            "st_q_head");                  // name

  BanbaValue head = headReg.getValue();

  WrapAddConstOp headWrapAdd =
      BanbaSugar::createOp<WrapAddConstOp>(head,      // a
                                           1,         // constant
                                           stQDepth); // modulo

  BanbaValue headPlusOne =
      BanbaSugar::createNamedWire(headWrapAdd.getSum(), "st_q_head_plus_one");

  headReg.driveNext(BanbaSugar::select(wrRespValid, headPlusOne, head));

  BanbaSugar::comment("---- Finished updating st_q_head ----");

  BanbaSugar::comment("---- Updating st_q_issue ----");

  BanbaReg issueReg =
      BanbaSugar::createReg(getClk(),                      // clk
                            getRst(),                      // rst
                            BanbaValue(0, stPointerWidth), // resetValue
                            "st_q_issue");                 // name

  BanbaValue issue = issueReg.getValue();

  WrapAddConstOp issueWrapAdd =
      BanbaSugar::createOp<WrapAddConstOp>(issue,     // a
                                           1,         // constant
                                           stQDepth); // modulo

  BanbaValue issuePlusOne =
      BanbaSugar::createNamedWire(issueWrapAdd.getSum(), "st_q_issue_plus_one");

  issueReg.driveNext(BanbaSugar::select(stIssueTransfer, issuePlusOne, issue));

  BanbaSugar::comment("---- Finished updating st_q_issue ----");

  BanbaSugar::comment("---- Updating no_store_to_issue ----");

  BanbaReg noStoreToIssueReg =
      BanbaSugar::createReg(getClk(),             // clk
                            getRst(),             // rst
                            BanbaValue(1, 1),     // resetValue
                            "no_store_to_issue"); // name

  BanbaValue noStoreToIssue = noStoreToIssueReg.getValue();

  BanbaValue newStoreAllocating = BanbaSugar::createNamedWire(
      BanbaSugar::createOp<OrReduceOp>(getNumStores()).getReduced(),
      "new_store_allocating");

  BanbaSugar::comment({"The last store that waits to be issued is issued",
                       "when st_q_issue advances to st_q_tail."});
  BanbaValue lastStoreIssued = BanbaSugar::createNamedWire(
      stIssueTransfer & (issuePlusOne == tail), "last_store_issued");

  noStoreToIssueReg.driveNext((noStoreToIssue | lastStoreIssued) &
                              ~newStoreAllocating);

  BanbaSugar::comment("---- Finished updating no_store_to_issue ----");

  BanbaSugar::comment("---- Updating st_q_addr_valid ----");

  BanbaReg addrValidReg =
      BanbaSugar::createReg(getClk(),                // clk
                            getRst(),                // rst
                            BanbaValue(0, stQDepth), // resetValue
                            "st_q_addr_valid");      // name

  BanbaValue addrValid = addrValidReg.getValue();

  addrValidReg.driveNext(addrWen | (addrValid & ~allocating));

  BanbaSugar::comment("---- Finished updating st_q_addr_valid ----");

  BanbaSugar::comment("---- Updating st_q_addr ----");

  BanbaSugar::comment({"Each entry has a register for its address.",
                       "The register takes the address from the store port",
                       "when the bit of the entry in st_q_addr_wen is 1."});

  SmallVector<Value> addrValues;
  for (unsigned i = 0; i < stQDepth; ++i) {
    BanbaReg addrReg =
        BanbaSugar::createReg(getClk(),                          // clk
                              getRst(),                          // rst
                              BanbaValue(0, addrWidth),          // resetValue
                              "st_q_addr_" + std::to_string(i)); // name

    BanbaValue addr = addrReg.getValue();

    addrReg.driveNext(BanbaSugar::select(addrWen[i], addrIn[i], addr));

    addrValues.push_back(addr);
  }

  BanbaSugar::comment("---- Finished updating st_q_addr ----");

  if (kernelConfig.getNumStPorts() > 1) {
    BanbaSugar::comment("---- Updating st_q_port_idx ----");

    BanbaSugar::comment(
        {"Each entry has a register for the index of its store port.",
         "The register takes the index from the group allocator",
         "when the entry is allocated."});

    SmallVector<Value> portIdxValues;
    for (unsigned i = 0; i < stQDepth; ++i) {
      BanbaReg portIdxReg =
          BanbaSugar::createReg(getClk(),                      // clk
                                getRst(),                      // rst
                                BanbaValue(0, stPortIdxWidth), // resetValue
                                "st_q_port_idx_" + std::to_string(i)); // name

      BanbaValue portIdx = portIdxReg.getValue();

      portIdxReg.driveNext(
          BanbaSugar::select(allocating[i], portIdxGa[i], portIdx));

      portIdxValues.push_back(portIdx);
    }

    BanbaSugar::comment("---- Finished updating st_q_port_idx ----");

    driveStQPortIdx(BanbaSugar::concatToArray(portIdxValues));
  } else {
    driveStQPortIdx(BanbaSugar::zeroValue(getStQPortIdx().getType()));
  }

  BanbaSugar::comment("---- Computing outputs ----");

  Type oneHotType = BanbaSugarScope::getBuilder().getIntegerType(stQDepth);

  BanbaValue headOneHot =
      BanbaSugar::createOp<IntToOneHotOp>(oneHotType, // type of one_hot
                                          head)       // index
          .getOneHot();

  OrReduceOp orReduce = BanbaSugar::createOp<OrReduceOp>(isAllocated);

  driveStQIsAllocated(isAllocated);
  driveStQTail(tail);
  driveStQHead(head);
  driveStQHeadOneHot(headOneHot);
  driveStQIssue(issue);
  driveNoStoreToIssue(noStoreToIssue);
  driveStQEmpty(~orReduce.getReduced());
  driveStQAddrValid(addrValid);
  driveStQAddr(BanbaSugar::concatToArray(addrValues));
}
