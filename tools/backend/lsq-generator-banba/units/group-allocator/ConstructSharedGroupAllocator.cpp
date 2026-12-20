#include "BanbaDialect.h"
#include "BanbaSugar.h"

using namespace banba;

void shared::GroupAllocatorOp::constructRegion() {
  BanbaSugarScope scope(getOperation());

  setModComment(getOperation(), ModComment);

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

  BanbaValue groupInitReady = BanbaSugar::createNamedWire(
      readyGen.getGroupInitReady(), "group_init_ready");

  BanbaValue groupAllocate = BanbaSugar::createNamedWire(
      groupInitReady & getGroupInitValid(), "group_allocate");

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

  driveGroupInitReady(groupInitReady);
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

  setModComment(getOperation(), ModComment);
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
