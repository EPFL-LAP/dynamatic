#include "BanbaDialect.h"
#include "BanbaSugar.h"

using namespace mlir;
using namespace banba;

void PortDecodeOp::constructRegion() {
  BanbaSugarScope scope(getOperation());

  setModComment(getOperation(), ModComment);

  BanbaValue entryPortIdx = getEntryPortIdx();
  unsigned numPorts = getNumPorts();

  auto entryPortIdxType =
      cast<circt::hw::ArrayType>(getEntryPortIdx().getType());
  unsigned numEntries = entryPortIdxType.getNumElements();

  if (numPorts == 1) {
    BanbaSugar::comment(
        {"There is one port,", "so the one-hot value of each entry is 1."});

    driveEntryPortIdxOneHot(~BanbaValue(0, numEntries));
  } else {
    Type oneHotType = BanbaSugarScope::getBuilder().getIntegerType(numPorts);

    BanbaSugar::comment(
        {"Each entry has an IntToOneHot unit,",
         "which converts the port index of the entry to a one-hot value."});

    SharedModuleKey intToOneHotModuleKey = newSharedModuleKey();

    SmallVector<Value> oneHots;
    for (unsigned i = 0; i < numEntries; ++i) {
      IntToOneHotOp intToOneHot =
          BanbaSugar::createOp<IntToOneHotOp>(oneHotType, // type of one_hot
                                              entryPortIdx[i]); // index

      setSharedModule(intToOneHot, intToOneHotModuleKey);

      oneHots.push_back(BanbaSugar::createNamedWire(
          intToOneHot.getOneHot(), "port_one_hot_" + std::to_string(i)));
    }

    driveEntryPortIdxOneHot(BanbaSugar::concatToArray(oneHots));
  }
}

void PayloadMuxOp::constructRegion() {
  BanbaSugarScope scope(getOperation());

  setModComment(getOperation(), ModComment);

  BanbaValue portPayload = getPortPayload();
  BanbaValue entryPortIdxOneHot = getEntryPortIdxOneHot();

  auto entryPayloadType =
      cast<circt::hw::ArrayType>(getEntryPayload().getType());
  unsigned numEntries = entryPayloadType.getNumElements();

  BanbaSugar::comment({"Each entry has a multiplexer (OneHotMux),",
                       "which selects one of the port payloads",
                       "with the one-hot port index of the entry."});

  SharedModuleKey oneHotMuxModuleKey = newSharedModuleKey();

  SmallVector<Value> entryPayloads;
  for (unsigned i = 0; i < numEntries; ++i) {
    OneHotMuxOp mux =
        BanbaSugar::createOp<OneHotMuxOp>(entryPortIdxOneHot[i], // one_hot_sel
                                          portPayload);          // inputs

    setSharedModule(mux, oneHotMuxModuleKey);

    entryPayloads.push_back(BanbaSugar::createNamedWire(
        mux.getSelected(), "entry_payload_" + std::to_string(i)));
  }

  driveEntryPayload(BanbaSugar::concatToArray(entryPayloads));
}

void WantsPortPayloadOp::constructRegion() {
  BanbaSugarScope scope(getOperation());

  setModComment(getOperation(), ModComment);

  BanbaValue entryPortIdxOneHot = getEntryPortIdxOneHot();
  BanbaValue entryPayloadMissing = getEntryPayloadMissing();

  Type oneHotsType = getEntryPortIdxOneHot().getType();

  if (isa<IntegerType>(oneHotsType)) {
    BanbaSugar::comment({"There is one port,",
                         "so an entry that misses its payload",
                         "wants the payload of that port."});

    driveEntryWantsPortPayload(entryPayloadMissing);
  } else {
    auto oneHotsArrayType = cast<circt::hw::ArrayType>(oneHotsType);
    unsigned numEntries = oneHotsArrayType.getNumElements();

    BanbaValue zero = BanbaSugar::zeroValue(oneHotsArrayType.getElementType());

    BanbaSugar::comment(
        {"The one-hot port index of each entry,",
         "zeroed for an entry that is not missing its payload."});

    SmallVector<Value> maskedOneHots;
    for (unsigned i = 0; i < numEntries; ++i)
      maskedOneHots.push_back(BanbaSugar::select(entryPayloadMissing[i],
                                                 entryPortIdxOneHot[i], zero));

    driveEntryWantsPortPayload(BanbaSugar::concatToArray(maskedOneHots));
  }
}

void HandshakeTransferOp::constructRegion() {
  BanbaSugarScope scope(getOperation());

  setModComment(getOperation(), ModComment);

  BanbaValue entryWantsPortPayload = getEntryWantsPortPayload();
  BanbaValue portValid = getPortValid();

  Type wantsType = getEntryWantsPortPayload().getType();

  if (auto wantsIntType = dyn_cast<IntegerType>(wantsType)) {
    BanbaValue zero(0, wantsIntType.getWidth());

    BanbaSugar::comment(
        {"There is one port.",
         "The port is ready when any entry wants its payload."});

    OrReduceOp orReduce =
        BanbaSugar::createOp<OrReduceOp>(entryWantsPortPayload);

    drivePortReady(orReduce.getReduced());

    BanbaSugar::comment({"The entries that want the payload,",
                         "zeroed when the port is not valid."});

    driveEntryWantsValidPayload(
        BanbaSugar::select(portValid, entryWantsPortPayload, zero));
  } else {
    auto wantsArrayType = cast<circt::hw::ArrayType>(wantsType);
    unsigned numEntries = wantsArrayType.getNumElements();

    SmallVector<Value> wantsOfEachEntry;
    for (unsigned i = 0; i < numEntries; ++i)
      wantsOfEachEntry.push_back(entryWantsPortPayload[i]);

    BanbaSugar::comment("A port is ready when any entry wants its payload.");

    OrReduceOp orReduce = BanbaSugar::createOp<OrReduceOp>(wantsOfEachEntry);

    drivePortReady(orReduce.getReduced());

    BanbaSugar::comment({"The ports that each entry wants a payload from,",
                         "zeroed for a port that is not valid."});

    SmallVector<Value> wantsValidOfEachEntry;
    for (unsigned i = 0; i < numEntries; ++i)
      wantsValidOfEachEntry.push_back(BanbaValue(wantsOfEachEntry[i]) &
                                      portValid);

    driveEntryWantsValidPayload(
        BanbaSugar::concatToArray(wantsValidOfEachEntry));
  }
}

void ArbitrationOp::constructRegion() {
  BanbaSugarScope scope(getOperation());

  setModComment(getOperation(), ModComment);

  BanbaValue entryWantsValidPayload = getEntryWantsValidPayload();
  BanbaValue queueHeadOneHot = getQueueHeadOneHot();

  unsigned numEntries =
      cast<IntegerType>(getQueueHeadOneHot().getType()).getWidth();

  if (isa<IntegerType>(getEntryWantsValidPayload().getType())) {
    BanbaSugar::comment(
        {"With a single port,",
         "the entries in the queue get their payloads in order.",
         "Each entry checks:", "1) is it missing its payload",
         "2) is the entry before it **not** missing its payload",
         "This can only be true for the entry",
         "that should get the payload next.",
         "(When all entries are missing their payloads,",
         "the entry that should get the payload next is the head.)"});

    SmallVector<Value> gettingBits;
    for (unsigned i = 0; i < numEntries; ++i) {
      unsigned previous = (i + numEntries - 1) % numEntries;

      BanbaValue wants = entryWantsValidPayload[i];
      BanbaValue previousWants = entryWantsValidPayload[previous];

      gettingBits.push_back(wants & (~previousWants | queueHeadOneHot[i]));
    }

    driveEntriesGettingPayload(BanbaSugar::concatToInt(gettingBits));
  } else {
    auto wantsArrayType =
        cast<circt::hw::ArrayType>(getEntryWantsValidPayload().getType());
    unsigned numPorts =
        cast<IntegerType>(wantsArrayType.getElementType()).getWidth();

    BanbaSugar::comment(
        {"entry_wants_valid_payload has one element for each entry,",
         "and each element has one bit for each port.",
         "For port p, we collect bit p of each element into port_<p>_column,",
         "which then has one bit for each entry.",
         "Each port picks the oldest entry of its column",
         "(CyclicPriorityMasking, starting from the head)."});

    SharedModuleKey cyclicPriorityMaskingModuleKey = newSharedModuleKey();

    SmallVector<Value> oldestOfEachPort;
    for (unsigned port = 0; port < numPorts; ++port) {
      SmallVector<Value> columnBits;
      for (unsigned i = 0; i < numEntries; ++i)
        columnBits.push_back(entryWantsValidPayload[i][port]);

      BanbaValue column = BanbaSugar::createNamedWire(
          BanbaSugar::concatToInt(columnBits),
          "port_" + std::to_string(port) + "_column");

      CyclicPriorityMaskingOp cyclicPriorityMasking =
          BanbaSugar::createOp<CyclicPriorityMaskingOp>(
              column,           // input
              queueHeadOneHot); // head_one_hot

      setSharedModule(cyclicPriorityMasking, cyclicPriorityMaskingModuleKey);

      oldestOfEachPort.push_back(BanbaSugar::createNamedWire(
          cyclicPriorityMasking.getMasked(),
          "port_" + std::to_string(port) + "_oldest"));
    }

    BanbaSugar::comment({"Each port picks one entry,",
                         "and the picks of the ports are OR-ed together."});

    OrReduceOp orReduce = BanbaSugar::createOp<OrReduceOp>(oldestOfEachPort);

    driveEntriesGettingPayload(orReduce.getReduced());
  }
}

void shared::StAddrDispatcherOp::constructRegion() {
  BanbaSugarScope scope(getOperation());

  setModComment(getOperation(), ModComment);
  setSvFileSuffix(getOperation(), "st_addr_dispatcher");

  ArchConfigAttr archConfig = BanbaSugarScope::getArchConfig();
  KernelConfigAttr kernelConfig = BanbaSugarScope::getKernelConfig();

  unsigned stQDepth = archConfig.getStQDepth();
  unsigned numStPorts = kernelConfig.getNumStPorts();

  BanbaValue entryIsAllocated = getEntryIsAllocated();
  BanbaValue entryPayloadValid = getEntryPayloadValid();

  BanbaSugar::comment({"An entry is missing its payload when it is allocated",
                       "but its payload is not valid yet."});

  BanbaValue entryPayloadMissing = BanbaSugar::createNamedWire(
      entryIsAllocated & ~entryPayloadValid, "entry_payload_missing");

  Types t(kernelConfig.getContext());

  // With one port, the one-hots are one integer with one bit for each entry.
  // With more ports, the one-hots are an array with one element for each entry.
  Type oneHotsType;
  if (numStPorts == 1) {
    oneHotsType = t.Int(stQDepth);
  } else {
    oneHotsType = t.Array(stQDepth, numStPorts);
  }

  BanbaSugar::comment(
      "Decode each entry's port index to a one-hot port selector.");

  PortDecodeOp portDecode = BanbaSugar::createOp<PortDecodeOp>(
      oneHotsType,       // type of entry_port_idx_one_hot
      getEntryPortIdx(), // entry_port_idx
      numStPorts);       // num_ports

  BanbaValue entryPortIdxOneHot = BanbaSugar::createNamedWire(
      portDecode.getEntryPortIdxOneHot(), "entry_port_idx_one_hot");

  BanbaSugar::comment(
      "Each entry's payload is its assigned port's incoming payload.");

  PayloadMuxOp payloadMux = BanbaSugar::createOp<PayloadMuxOp>(
      getEntryPayload().getType(), // type of entry_payload
      getPortPayload(),            // port_payload
      entryPortIdxOneHot);         // entry_port_idx_one_hot

  BanbaSugar::comment({"Per entry that is missing its payload,",
                       "the one-hot of the port it is waiting on."});

  WantsPortPayloadOp wantsPortPayload =
      BanbaSugar::createOp<WantsPortPayloadOp>(
          entryPortIdxOneHot,   // entry_port_idx_one_hot
          entryPayloadMissing); // entry_payload_missing

  BanbaValue entryWantsPortPayload = BanbaSugar::createNamedWire(
      wantsPortPayload.getEntryWantsPortPayload(), "entry_wants_port_payload");

  BanbaSugar::comment({"A port is ready when any entry waits on it;",
                       "an entry's options are its port gated by port_valid."});

  HandshakeTransferOp handshakeTransfer =
      BanbaSugar::createOp<HandshakeTransferOp>(
          entryWantsPortPayload, // entry_wants_port_payload
          getPortValid());       // port_valid

  BanbaValue entryWantsValidPayload =
      BanbaSugar::createNamedWire(handshakeTransfer.getEntryWantsValidPayload(),
                                  "entry_wants_valid_payload");

  BanbaSugar::comment({"Write-enable the oldest entry waiting on each port",
                       "(cyclic priority masking from the head)."});

  ArbitrationOp arbitration = BanbaSugar::createOp<ArbitrationOp>(
      entryWantsValidPayload, // entry_wants_valid_payload
      getQueueHeadOneHot());  // queue_head_one_hot

  drivePortReady(handshakeTransfer.getPortReady());
  driveEntryPayload(payloadMux.getEntryPayload());
  driveEntriesGettingPayload(arbitration.getEntriesGettingPayload());
}
