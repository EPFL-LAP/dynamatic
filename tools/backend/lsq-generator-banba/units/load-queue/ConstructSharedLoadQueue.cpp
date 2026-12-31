#include "BanbaDialect.h"
#include "BanbaSugar.h"

using namespace banba;

void shared::LoadQueueOp::constructRegion() {
  BanbaSugarScope scope(getOperation());

  setModComment(getOperation(), ModComment);
  setSvFileSuffix(getOperation(), "queues");

  ArchConfigAttr archConfig = BanbaSugarScope::getArchConfig();
  KernelConfigAttr kernelConfig = BanbaSugarScope::getKernelConfig();

  unsigned ldQDepth = archConfig.getLdQDepth();
  unsigned ldPointerWidth = archConfig.getLdPointerWidth();
  unsigned ldPortIdxWidth = kernelConfig.getLdPortIdxWidth();

  BanbaValue allocating = getLdQAllocating();
  BanbaValue ldIssueTransfer = getLdIssueTransfer();
  BanbaValue portIdxGa = getLdQPortIdxGa();

  BanbaSugar::comment("---- Updating ld_q_tail ----");

  BanbaReg tailReg =
      BanbaSugar::createReg(getClk(),                      // clk
                            getRst(),                      // rst
                            BanbaValue(0, ldPointerWidth), // resetValue
                            "ld_q_tail");                  // name

  BanbaValue tail = tailReg.getValue();

  BanbaValue numLoads = BanbaSugar::trunc(getNumLoads(), ldPointerWidth);

  if (llvm::isPowerOf2_32(ldQDepth)) {
    BanbaSugar::comment(
        {"The depth is a power of two,",
         "so num_loads has one more bit than a pointer,",
         "to hold the depth itself.",
         "Advancing by the depth is advancing by 0,",
         "so the highest bit of num_loads is dropped before the addition."});
  }

  WrapAddOp tailWrapAdd = BanbaSugar::createOp<WrapAddOp>(tail,      // a
                                                          numLoads,  // b
                                                          ldQDepth); // modulo

  tailReg.driveNext(tailWrapAdd.getSum());

  BanbaSugar::comment("---- Finished updating ld_q_tail ----");

  BanbaSugar::comment("---- Updating ld_q_head ----");

  BanbaReg headReg =
      BanbaSugar::createReg(getClk(),                      // clk
                            getRst(),                      // rst
                            BanbaValue(0, ldPointerWidth), // resetValue
                            "ld_q_head");                  // name

  BanbaValue head = headReg.getValue();

  WrapAddConstOp headWrapAdd =
      BanbaSugar::createOp<WrapAddConstOp>(head,      // a
                                           1,         // constant
                                           ldQDepth); // modulo

  BanbaValue headPlusOne =
      BanbaSugar::createNamedWire(headWrapAdd.getSum(), "ld_q_head_plus_one");

  headReg.driveNext(BanbaSugar::select(ldIssueTransfer, headPlusOne, head));

  Type oneHotType = BanbaSugarScope::getBuilder().getIntegerType(ldQDepth);

  BanbaValue headOneHot = BanbaSugar::createNamedWire(
      BanbaSugar::createOp<IntToOneHotOp>(oneHotType, // type of one_hot
                                          head)       // index
          .getOneHot(),
      "ld_q_head_one_hot");

  BanbaSugar::comment("---- Finished updating ld_q_head ----");

  BanbaSugar::comment("---- Updating ld_q_is_allocated ----");

  BanbaReg isAllocatedReg =
      BanbaSugar::createReg(getClk(),                // clk
                            getRst(),                // rst
                            BanbaValue(0, ldQDepth), // resetValue
                            "ld_q_is_allocated");    // name

  BanbaValue isAllocated = isAllocatedReg.getValue();

  BanbaSugar::comment("The load at the head is deallocated when it issues.");
  BanbaValue deallocating = BanbaSugar::createNamedWire(
      BanbaSugar::select(ldIssueTransfer,          // sel
                         headOneHot,               // trueValue
                         BanbaValue(0, ldQDepth)), // falseValue
      "ld_q_deallocating");

  isAllocatedReg.driveNext(allocating | (isAllocated & ~deallocating));

  BanbaSugar::comment("---- Finished updating ld_q_is_allocated ----");

  if (kernelConfig.getNumLdPorts() > 1) {
    BanbaSugar::comment("---- Updating ld_q_port_idx ----");

    BanbaSugar::comment(
        {"Each entry has a register for the index of its load port.",
         "The register takes the index from the group allocator",
         "when the entry is allocated."});

    SmallVector<Value> portIdxValues;
    for (unsigned i = 0; i < ldQDepth; ++i) {
      BanbaReg portIdxReg =
          BanbaSugar::createReg(getClk(),                      // clk
                                getRst(),                      // rst
                                BanbaValue(0, ldPortIdxWidth), // resetValue
                                "ld_q_port_idx_" + std::to_string(i)); // name

      BanbaValue portIdx = portIdxReg.getValue();

      portIdxReg.driveNext(
          BanbaSugar::select(allocating[i], portIdxGa[i], portIdx));

      portIdxValues.push_back(portIdx);
    }

    BanbaSugar::comment("---- Finished updating ld_q_port_idx ----");

    driveLdQPortIdx(BanbaSugar::concatToArray(portIdxValues));
  } else {
    driveLdQPortIdx(BanbaSugar::zeroValue(getLdQPortIdx().getType()));
  }

  BanbaSugar::comment("---- Computing outputs ----");

  OrReduceOp orReduce = BanbaSugar::createOp<OrReduceOp>(isAllocated);

  driveLdQIsAllocated(isAllocated);
  driveLdQHead(head);
  driveLdQTail(tail);
  driveLdQEmpty(~orReduce.getReduced());
}
