#include "BanbaDialect.h"
#include "BanbaSugar.h"

using namespace banba;

void shared::GroupAllocatorOp::constructRegion() {
  BanbaSugarScope scope(getOperation());
  ArchConfigAttr archConfig = BanbaSugarScope::getArchConfig();

  setModComment(getOperation(), ModComment);
  setSvFileSuffix(getOperation(), "group_allocator");

  shared::FreeEntryCalcOp freeEntryCalc =
      BanbaSugar::createOpFromConfig<shared::FreeEntryCalcOp>();

  shared::ReadyGenOp readyGen =
      BanbaSugar::createOpFromConfig<shared::ReadyGenOp>();

  shared::PortIdxGenOp portIdxGen =
      BanbaSugar::createOpFromConfig<shared::PortIdxGenOp>();

  shared::OrderMatrixGenOp orderMatrixGen =
      BanbaSugar::createOpFromConfig<shared::OrderMatrixGenOp>();

  shared::NumLoadsStoresGenOp numLoadsStoresGen =
      BanbaSugar::createOpFromConfig<shared::NumLoadsStoresGenOp>();

  shared::AllocatingGenOp allocatingGen =
      BanbaSugar::createOpFromConfig<shared::AllocatingGenOp>();

  BanbaValue ldNumFreeEntries = BanbaSugar::createNamedWire(
      freeEntryCalc.getLdNumFreeEntries(), "ld_num_free_entries");

  BanbaValue stNumFreeEntries = BanbaSugar::createNamedWire(
      freeEntryCalc.getStNumFreeEntries(), "st_num_free_entries");

  BanbaValue numLoads =
      BanbaSugar::createNamedWire(numLoadsStoresGen.getNumLoads(), "num_loads");

  BanbaValue numStores = BanbaSugar::createNamedWire(
      numLoadsStoresGen.getNumStores(), "num_stores");

  Value groupAllocate;
  if (archConfig.getGaFifoDepth() > 0) {
    shared::GaFifoOp gaFifo =
        BanbaSugar::createOpFromConfig<shared::GaFifoOp>();

    BanbaValue bufferedGroupInitValid = BanbaSugar::createNamedWire(
        gaFifo.getBufferedGroupInitValid(), "buffered_group_init_valid");

    BanbaValue bufferedGroupInitReady = BanbaSugar::createNamedWire(
        readyGen.getGroupInitReady(), "buffered_group_init_ready");

    groupAllocate = BanbaSugar::createNamedWire(
        bufferedGroupInitReady & bufferedGroupInitValid, "group_allocate");

    gaFifo.driveClk(getClk());
    gaFifo.driveRst(getRst());
    gaFifo.driveGroupInitValid(getGroupInitValid());
    gaFifo.driveGroupAllocate(groupAllocate);

    driveGroupInitReady(gaFifo.getGroupInitReady());
  } else {
    BanbaValue groupInitReady = BanbaSugar::createNamedWire(
        readyGen.getGroupInitReady(), "group_init_ready");

    groupAllocate = BanbaSugar::createNamedWire(
        groupInitReady & getGroupInitValid(), "group_allocate");

    driveGroupInitReady(groupInitReady);
  }

  freeEntryCalc.driveLdQHead(getLdQHead());
  freeEntryCalc.driveLdQTail(getLdQTail());
  freeEntryCalc.driveStQHead(getStQHead());
  freeEntryCalc.driveStQTail(getStQTail());
  freeEntryCalc.driveLdQEmpty(getLdQEmpty());
  freeEntryCalc.driveStQEmpty(getStQEmpty());

  readyGen.driveLdNumFreeEntries(ldNumFreeEntries);
  readyGen.driveStNumFreeEntries(stNumFreeEntries);

  portIdxGen.driveGroupAllocate(groupAllocate);
  portIdxGen.driveLdQTail(getLdQTail());
  portIdxGen.driveStQTail(getStQTail());

  orderMatrixGen.driveGroupAllocate(groupAllocate);
  orderMatrixGen.driveLdQTail(getLdQTail());
  orderMatrixGen.driveStQTail(getStQTail());

  numLoadsStoresGen.driveGroupAllocate(groupAllocate);

  allocatingGen.driveNumLoads(numLoads);
  allocatingGen.driveNumStores(numStores);
  allocatingGen.driveLdQTail(getLdQTail());
  allocatingGen.driveStQTail(getStQTail());

  driveLdQAllocating(allocatingGen.getLdQAllocating());
  driveNumLoads(numLoads);
  driveStQAllocating(allocatingGen.getStQAllocating());
  driveNumStores(numStores);
  driveStoreIsOlderGa(orderMatrixGen.getStoreIsOlderGa());
  driveLdQPortIdx(portIdxGen.getLdQPortIdx());
  driveStQPortIdx(portIdxGen.getStQPortIdx());
}

void shared::FreeEntryCalcOp::constructRegion() {
  BanbaSugarScope scope(getOperation());
  ArchConfigAttr archConfig = BanbaSugarScope::getArchConfig();

  setModComment(getOperation(), ModComment);

  WrapSubOp ldWrapSub =
      BanbaSugar::createOp<WrapSubOp>(getLdQHead(),              // a
                                      getLdQTail(),              // b
                                      archConfig.getLdQDepth()); // modulo

  WrapSubOp stWrapSub =
      BanbaSugar::createOp<WrapSubOp>(getStQHead(),              // a
                                      getStQTail(),              // b
                                      archConfig.getStQDepth()); // modulo

  unsigned ldNumFreeEntriesWidth = archConfig.getNumLoadsWidth();
  unsigned stNumFreeEntriesWidth = archConfig.getNumStoresWidth();

  BanbaValue ldDifference =
      BanbaSugar::zext(ldWrapSub.getDifference(), ldNumFreeEntriesWidth);
  BanbaValue stDifference =
      BanbaSugar::zext(stWrapSub.getDifference(), stNumFreeEntriesWidth);

  BanbaValue ldQDepth(archConfig.getLdQDepth(), ldNumFreeEntriesWidth);
  BanbaValue stQDepth(archConfig.getStQDepth(), stNumFreeEntriesWidth);

  BanbaSugar::comment(
      {"head - tail is 0 for both an empty queue and a full queue.",
       "An empty queue has all of its entries free."});

  driveLdNumFreeEntries(
      BanbaSugar::select(getLdQEmpty(), ldQDepth, ldDifference));
  driveStNumFreeEntries(
      BanbaSugar::select(getStQEmpty(), stQDepth, stDifference));
}

void shared::ReadyGenOp::constructRegion() {
  BanbaSugarScope scope(getOperation());
  ArchConfigAttr archConfig = BanbaSugarScope::getArchConfig();
  KernelConfigAttr kernelConfig = BanbaSugarScope::getKernelConfig();

  setModComment(getOperation(), ModComment);

  SmallVector<Value> groupReadyBits;
  for (unsigned group = 0; group < kernelConfig.getNumGroups(); ++group) {
    // Each constant has the bitwidth of the value that the constant
    // is compared with.
    BanbaValue numLoads(kernelConfig.getNumLdsPerGroup()[group],
                        archConfig.getNumLoadsWidth());
    BanbaValue numStores(kernelConfig.getNumStsPerGroup()[group],
                         archConfig.getNumStoresWidth());

    BanbaValue loadsFit = getLdNumFreeEntries() >= numLoads;
    BanbaValue storesFit = getStNumFreeEntries() >= numStores;

    std::string name = "group_" + std::to_string(group) + "_ready";
    groupReadyBits.push_back(
        BanbaSugar::createNamedWire(loadsFit & storesFit, name));
  }

  driveGroupInitReady(BanbaSugar::concatToInt(groupReadyBits));
}

/// Creates the ports of one group, for one queue, as a named wire:
/// an array with one element for each entry of the queue.
/// The function is used for the load queue and for the store queue.
/// The points below are written for the load queue,
/// and are the same for the store queue, with stores in place of loads.
/// - Element i is the port of load i of the group.
/// - A group can have fewer loads than the queue has entries:
///   each element after the last load of the group is zero.
/// - We join the ports into one integer and zero-extend the integer,
///   then cast the integer to the type of the array.
///   The SystemVerilog is then one short line for each group.
///   e.g. `wire [3:0] group_1_ld_ports = {3'h0, 1'h1};`
/// - A group with no loads is a zero constant.
///
/// - 'ports' is the port of each load of the group, from the kernel config.
/// - 'portIdxWidth' is the bitwidth of one port.
/// - 'portsType' is the type of the array.
/// - 'name' is the name of the wire.
static BanbaValue createPortsOfGroup(ArrayRef<int32_t> ports,
                                     unsigned portIdxWidth, Type portsType,
                                     StringRef name) {
  unsigned bitwidth = circt::hw::getBitWidth(portsType);

  Value portsInt;
  if (ports.empty()) {
    portsInt = BanbaValue(0, bitwidth);
  } else {
    SmallVector<Value> portConstants;
    for (int32_t port : ports)
      portConstants.push_back(BanbaValue(port, portIdxWidth));

    portsInt =
        BanbaSugar::zext(BanbaSugar::concatToInt(portConstants), bitwidth);
  }

  return BanbaSugar::createNamedWire(BanbaSugar::castTo(portsInt, portsType),
                                     name);
}

/// Creates the port index output of one queue,
/// and returns the value that drives the output.
/// The function is used for the load queue and for the store queue.
/// The points below are written for the load queue,
/// and are the same for the store queue, with stores in place of loads.
/// - With one load port, each port index is 0:
///   the output is a zero constant, and nothing else is created.
/// - Otherwise, we create the ports of each group (createPortsOfGroup),
///   and select the ports of the allocating group.
/// - With a single group, the selected ports are those of the group
///   when the group is allocating, and zero otherwise.
/// - With more than one group, the ROM has one element for each group,
///   and a OneHotMuxOp selects the element of the allocating group.
/// - The selected ports start at entry 0.
///   A CyclicLeftShiftOp rotates the ports by the tail pointer,
///   so that the port of load 0 of the group is at the tail of the queue.
///
/// - 'queue' is "ld" or "st", and is used in the names of the wires.
/// - 'numPorts' is the number of load ports of the LSQ.
/// - 'portIdxOfEachGroup' is the port of each load of each group,
///   from the kernel config.
/// - 'portIdxWidth' is the bitwidth of one port.
/// - 'portsType' is the type of the output.
/// - 'groupAllocate' is the one-hot signal of the allocating group.
/// - 'tail' is the tail pointer of the queue.
static BanbaValue
createPortIdxOfQueue(const std::string &queue, unsigned numPorts,
                     ArrayRef<DenseI32ArrayAttr> portIdxOfEachGroup,
                     unsigned portIdxWidth, Type portsType, Value groupAllocate,
                     Value tail) {
  if (numPorts == 1) {
    return BanbaSugar::zeroValue(portsType);
  } else {
    SmallVector<Value> portsOfEachGroup;
    for (unsigned group = 0; group < portIdxOfEachGroup.size(); ++group) {
      std::string name =
          "group_" + std::to_string(group) + "_" + queue + "_ports";

      portsOfEachGroup.push_back(
          createPortsOfGroup(portIdxOfEachGroup[group], // ports
                             portIdxWidth,              // portIdxWidth
                             portsType,                 // portsType
                             name));                    // name
    }

    Value unshifted;
    if (portsOfEachGroup.size() == 1) {
      unshifted = BanbaSugar::select(groupAllocate, portsOfEachGroup[0],
                                     BanbaSugar::zeroValue(portsType));
    } else {
      BanbaValue rom = BanbaSugar::createNamedWire(
          BanbaSugar::concatToArray(portsOfEachGroup), queue + "_port_idx_rom");

      OneHotMuxOp mux =
          BanbaSugar::createOp<OneHotMuxOp>(groupAllocate, // one_hot_sel
                                            rom);          // inputs

      unshifted = mux.getSelected();
    }

    BanbaValue unshiftedWire =
        BanbaSugar::createNamedWire(unshifted, queue + "_q_port_idx_unshifted");

    CyclicLeftShiftOp shift =
        BanbaSugar::createOp<CyclicLeftShiftOp>(unshiftedWire, // data
                                                tail);         // shift_amount

    return shift.getShifted();
  }
}

void shared::PortIdxGenOp::constructRegion() {
  BanbaSugarScope scope(getOperation());
  KernelConfigAttr kernelConfig = BanbaSugarScope::getKernelConfig();

  setModComment(getOperation(), ModComment);

  driveLdQPortIdx(
      createPortIdxOfQueue("ld",                         // queue
                           kernelConfig.getNumLdPorts(), // numPorts
                           kernelConfig.getLdPortIdx(),  // portIdxOfEachGroup
                           kernelConfig.getLdPortIdxWidth(), // portIdxWidth
                           getLdQPortIdx().getType(),        // portsType
                           getGroupAllocate(),               // groupAllocate
                           getLdQTail()));                   // tail

  driveStQPortIdx(
      createPortIdxOfQueue("st",                         // queue
                           kernelConfig.getNumStPorts(), // numPorts
                           kernelConfig.getStPortIdx(),  // portIdxOfEachGroup
                           kernelConfig.getStPortIdxWidth(), // portIdxWidth
                           getStQPortIdx().getType(),        // portsType
                           getGroupAllocate(),               // groupAllocate
                           getStQTail()));                   // tail
}

void shared::OrderMatrixGenOp::constructRegion() {
  BanbaSugarScope scope(getOperation());
  KernelConfigAttr kernelConfig = BanbaSugarScope::getKernelConfig();

  // 'ldOrder' of the kernel config gives, for each load of each group,
  // the number of stores of the group that come before the load.
  // When each number is 0, no store is older than a load of its own group,
  // and the partial order matrix is zero.
  bool anyStoreBeforeALoad = false;
  for (DenseI32ArrayAttr ldOrderOfGroup : kernelConfig.getLdOrder())
    for (int32_t numStoresBefore : ldOrderOfGroup.asArrayRef())
      if (numStoresBefore != 0)
        anyStoreBeforeALoad = true;

  if (!anyStoreBeforeALoad) {
    setModComment(getOperation(), ZeroModComment);

    driveStoreIsOlderGa(BanbaSugar::zeroValue(getStoreIsOlderGa().getType()));
  } else {
    setModComment(getOperation(), ModComment);

    ArchConfigAttr archConfig = BanbaSugarScope::getArchConfig();
    unsigned ldQDepth = archConfig.getLdQDepth();
    unsigned stQDepth = archConfig.getStQDepth();

    BanbaValue groupAllocate = getGroupAllocate();
    ArrayRef<DenseI32ArrayAttr> ldOrder = kernelConfig.getLdOrder();

    // The partial order matrix has one row for each entry of the load queue,
    // and each row has one bit for each entry of the store queue.
    // Bit s of row l is 1 when store s is older than load l.
    //
    // We first build each row unshifted:
    // load 0 of the allocating group is row 0,
    // and store 0 of the allocating group is bit 0.
    // - A load with n stores before it has the lowest n bits of its row at 1.
    //   e.g. 2 stores before the load: ...0011
    // - Each group gives a constant for the row,
    //   which is kept when the group is allocating, and is zero otherwise.
    //   The row is the OR of these (OrReduceOp).
    // - This is the logic of a OneHotMuxOp, written here by hand,
    //   so that a group with no store before the load is left out.
    //   This avoids passing a huge array of almost all zeros to a ROM,
    //   which impairs the readability of the SystemVerilog.
    // - A row that each group is left out of is zero.
    //
    // We then rotate each row by the tail pointer of the store queue,
    // so that store 0 of the allocating group
    // is at the tail of the store queue.
    // A row that is zero is not rotated.
    SmallVector<Value> rows;
    for (unsigned load = 0; load < ldQDepth; ++load) {
      SmallVector<Value> rowOfEachGroup;
      for (unsigned group = 0; group < ldOrder.size(); ++group) {
        ArrayRef<int32_t> ldOrderOfGroup = ldOrder[group].asArrayRef();

        if (load < ldOrderOfGroup.size() && ldOrderOfGroup[load] != 0) {
          unsigned numStoresBefore = ldOrderOfGroup[load];
          BanbaValue storesBefore(
              llvm::maskTrailingOnes<uint32_t>(numStoresBefore), stQDepth);

          rowOfEachGroup.push_back(BanbaSugar::select(
              groupAllocate[group], storesBefore, BanbaValue(0, stQDepth)));
        }
      }

      if (rowOfEachGroup.empty()) {
        rows.push_back(BanbaValue(0, stQDepth));
      } else {
        std::string rowName = "load_" + std::to_string(load) + "_stores_before";

        Value unshiftedRow;
        if (rowOfEachGroup.size() == 1) {
          unshiftedRow = rowOfEachGroup[0];
        } else {
          OrReduceOp orReduce =
              BanbaSugar::createOp<OrReduceOp>(rowOfEachGroup);
          unshiftedRow = orReduce.getReduced();
        }

        BanbaValue unshiftedRowWire =
            BanbaSugar::createNamedWire(unshiftedRow, rowName + "_unshifted");

        CyclicLeftShiftOp shiftByStQTail =
            BanbaSugar::createOp<CyclicLeftShiftOp>(
                unshiftedRowWire, // data
                getStQTail());    // shift_amount

        rows.push_back(
            BanbaSugar::createNamedWire(shiftByStQTail.getShifted(), rowName));
      }
    }

    // The matrix is an array of rows,
    // so a CyclicLeftShiftOp on the matrix moves whole rows.
    // We rotate the matrix by the tail pointer of the load queue,
    // so that load 0 of the allocating group
    // is at the tail of the load queue.
    BanbaValue unshiftedMatrix = BanbaSugar::createNamedWire(
        BanbaSugar::concatToArray(rows), "store_is_older_ga_unshifted");

    CyclicLeftShiftOp shiftByLdQTail =
        BanbaSugar::createOp<CyclicLeftShiftOp>(unshiftedMatrix, // data
                                                getLdQTail());   // shift_amount

    driveStoreIsOlderGa(shiftByLdQTail.getShifted());
  }
}

void shared::NumLoadsStoresGenOp::constructRegion() {
  BanbaSugarScope scope(getOperation());
  ArchConfigAttr archConfig = BanbaSugarScope::getArchConfig();
  KernelConfigAttr kernelConfig = BanbaSugarScope::getKernelConfig();

  if (kernelConfig.getNumGroups() == 1) {
    setModComment(getOperation(), SingleGroupModComment);

    BanbaValue numLoads(kernelConfig.getNumLdsPerGroup()[0],
                        archConfig.getNumLoadsWidth());
    BanbaValue numStores(kernelConfig.getNumStsPerGroup()[0],
                         archConfig.getNumStoresWidth());

    BanbaValue zeroLoads(0, archConfig.getNumLoadsWidth());
    BanbaValue zeroStores(0, archConfig.getNumStoresWidth());

    driveNumLoads(BanbaSugar::select(getGroupAllocate(), numLoads, zeroLoads));
    driveNumStores(
        BanbaSugar::select(getGroupAllocate(), numStores, zeroStores));
  } else {
    setModComment(getOperation(), ModComment);

    BanbaValue numLoadsRom = BanbaSugar::arrayConstant(
        kernelConfig.getNumLdsPerGroup(), archConfig.getNumLoadsWidth());

    BanbaValue numStoresRom = BanbaSugar::arrayConstant(
        kernelConfig.getNumStsPerGroup(), archConfig.getNumStoresWidth());

    OneHotMuxOp numLoadsMux =
        BanbaSugar::createOp<OneHotMuxOp>(getGroupAllocate(), // one_hot_sel
                                          numLoadsRom);       // inputs

    OneHotMuxOp numStoresMux =
        BanbaSugar::createOp<OneHotMuxOp>(getGroupAllocate(), // one_hot_sel
                                          numStoresRom);      // inputs

    driveNumLoads(numLoadsMux.getSelected());
    driveNumStores(numStoresMux.getSelected());
  }
}

void shared::AllocatingGenOp::constructRegion() {
  BanbaSugarScope scope(getOperation());
  ArchConfigAttr archConfig = BanbaSugarScope::getArchConfig();
  KernelConfigAttr kernelConfig = BanbaSugarScope::getKernelConfig();

  setModComment(getOperation(), ModComment);

  // The loads and the stores are handled in the same way.
  // - Bit i of the unshifted mask is 1 when the number of loads
  //   of the allocating group is larger than i.
  //   e.g. 2 loads give the mask 0011
  // - No group has more loads than 'maxNumLoads',
  //   so we only compare for the bits below 'maxNumLoads',
  //   and the other bits of the mask are zero.
  // - When no group has a load, the whole mask is zero.
  // - The CyclicLeftShiftOp rotates the mask by the tail pointer,
  //   so that the block of 1s starts at the tail of the queue.
  ArrayRef<int32_t> numLdsPerGroup = kernelConfig.getNumLdsPerGroup();
  unsigned maxNumLoads =
      *std::max_element(numLdsPerGroup.begin(), numLdsPerGroup.end());

  SmallVector<Value> ldQAllocatingBits;
  for (unsigned entry = 0; entry < maxNumLoads; ++entry) {
    BanbaValue entryIndex(entry, archConfig.getNumLoadsWidth());
    ldQAllocatingBits.push_back(getNumLoads() > entryIndex);
  }

  Value ldQAllocatingUnshifted;
  if (maxNumLoads > 0) {
    ldQAllocatingUnshifted = BanbaSugar::zext(
        BanbaSugar::concatToInt(ldQAllocatingBits), archConfig.getLdQDepth());
  } else {
    ldQAllocatingUnshifted = BanbaValue(0, archConfig.getLdQDepth());
  }

  BanbaValue ldQAllocatingUnshiftedWire = BanbaSugar::createNamedWire(
      ldQAllocatingUnshifted, "ld_q_allocating_unshifted");

  CyclicLeftShiftOp ldQAllocating = BanbaSugar::createOp<CyclicLeftShiftOp>(
      ldQAllocatingUnshiftedWire, // data
      getLdQTail());              // shift_amount

  ArrayRef<int32_t> numStsPerGroup = kernelConfig.getNumStsPerGroup();
  unsigned maxNumStores =
      *std::max_element(numStsPerGroup.begin(), numStsPerGroup.end());

  SmallVector<Value> stQAllocatingBits;
  for (unsigned entry = 0; entry < maxNumStores; ++entry) {
    BanbaValue entryIndex(entry, archConfig.getNumStoresWidth());
    stQAllocatingBits.push_back(getNumStores() > entryIndex);
  }

  Value stQAllocatingUnshifted;
  if (maxNumStores > 0) {
    stQAllocatingUnshifted = BanbaSugar::zext(
        BanbaSugar::concatToInt(stQAllocatingBits), archConfig.getStQDepth());
  } else {
    stQAllocatingUnshifted = BanbaValue(0, archConfig.getStQDepth());
  }

  BanbaValue stQAllocatingUnshiftedWire = BanbaSugar::createNamedWire(
      stQAllocatingUnshifted, "st_q_allocating_unshifted");

  CyclicLeftShiftOp stQAllocating = BanbaSugar::createOp<CyclicLeftShiftOp>(
      stQAllocatingUnshiftedWire, // data
      getStQTail());              // shift_amount

  driveLdQAllocating(ldQAllocating.getShifted());
  driveStQAllocating(stQAllocating.getShifted());
}

void shared::GaFifoOp::constructRegion() {
  BanbaSugarScope scope(getOperation());
  ArchConfigAttr archConfig = BanbaSugarScope::getArchConfig();
  KernelConfigAttr kernelConfig = BanbaSugarScope::getKernelConfig();

  setModComment(getOperation(), ModComment);

  unsigned numGroups = kernelConfig.getNumGroups();

  BanbaValue groupInitValid = getGroupInitValid();
  BanbaValue groupAllocate = getGroupAllocate();

  BanbaSugar::comment(
      "The group allocation token is valid if any group wishes to allocate.");
  BanbaValue insValid = BanbaSugar::createNamedWire(
      BanbaSugar::createOp<OrReduceOp>(groupInitValid).getReduced(),
      "ins_valid");

  BanbaSugar::comment(
      {"Whether a group can leave the FIFO depends on which group it is,",
       "as each group has a different number of loads and stores.",
       "The group_allocate signal computes this",
       "by ANDing buffered_group_init_valid with the per-group ready signals.",
       "The FIFO therefore directly receives per-group \"transfer\" signals",
       "concatenated with each other: if there should be a transfer,",
       "we tell the FIFO its consumer is ready."});
  BanbaValue outsReady = BanbaSugar::createNamedWire(
      BanbaSugar::createOp<OrReduceOp>(groupAllocate).getReduced(),
      "outs_ready");

  BanbaSugar::comment(
      {"The data of this FIFO is valid signals concatenated together,",
       "so we don't need to use the \"extra\" valid signal of the FIFO."});
  FifoBreakROp fifo =
      BanbaSugar::createOp<FifoBreakROp>(getClk(),       // clk
                                         getRst(),       // rst
                                         groupInitValid, // ins
                                         insValid,       // ins_valid
                                         outsReady,      // outs_ready
                                         archConfig.getGaFifoDepth()); // depth

  BanbaValue fifoReady =
      BanbaSugar::createNamedWire(fifo.getInsReady(), "fifo_ready");

  if (numGroups > 1) {
    BanbaSugar::comment(
        {"group_init_ready is a per-group ready signal.",
         "Group allocation is mutually exclusive",
         "and all groups share one allocation FIFO,",
         "so all groups receive the single FIFO ready signal."});
  }
  SmallVector<Value> groupInitReadyBits(numGroups, fifoReady);

  driveGroupInitReady(BanbaSugar::concatToInt(groupInitReadyBits));
  driveBufferedGroupInitValid(fifo.getOuts());
}
