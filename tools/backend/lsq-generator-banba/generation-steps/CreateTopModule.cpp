#include "CreateTopModule.h"
#include "BanbaDialect.h"
#include "circt/Dialect/Comb/CombOps.h"
#include "circt/Dialect/HW/HWOps.h"
#include "circt/Dialect/HW/PortImplementation.h"
#include "mlir/IR/Builders.h"

using namespace mlir;
using namespace banba;

/// Adds an input port to the list of ports of the top hw.module.
///
/// - 'ports' is the list of ports.
/// - 'name' is the name of the input port.
/// - 'type' is the type of the input port.
/// - 'numInputs' is the number of input ports in 'ports'.
///   We add one to 'numInputs'.
///
/// Returns the index for this input
/// into the block arguments of the top hw.module.
static unsigned addInput(SmallVector<circt::hw::PortInfo> &ports,
                         StringRef name, Type type, unsigned &numInputs) {
  circt::hw::PortInfo port;
  port.name = StringAttr::get(type.getContext(), name);
  port.type = type;
  port.dir = circt::hw::ModulePort::Direction::Input;
  port.argNum = numInputs++;
  ports.push_back(port);

  return port.argNum;
}

/// Adds an output port to the list of ports of the top hw.module.
///
/// - 'ports' is the list of ports.
/// - 'name' is the name of the output port.
/// - 'type' is the type of the output port.
/// - 'numOutputs' is the number of output ports in 'ports'.
///   We add one to 'numOutputs'.
///
/// Returns the index for this output
/// into the vector 'outputs' of 'createTopModule'.
static unsigned addOutput(SmallVector<circt::hw::PortInfo> &ports,
                          StringRef name, Type type, unsigned &numOutputs) {
  circt::hw::PortInfo port;
  port.name = StringAttr::get(type.getContext(), name);
  port.type = type;
  port.dir = circt::hw::ModulePort::Direction::Output;
  port.argNum = numOutputs++;
  ports.push_back(port);

  return port.argNum;
}

/// Adds the input ports of a variadic input
/// to the list of ports of the top hw.module.
/// A variadic input is split into individual ports:
/// one input port for each element of the variadic input.
/// e.g. "ldAddr" has one element for each load port of the LSQ
///
/// - 'ports' is the list of ports.
/// - 'numElements' is the number of elements of the variadic input.
/// - The name of the input port of element i
///   is 'prefix', then i, then 'suffix'.
///   e.g. with 'prefix' "ldAddr_" and 'suffix' "_valid",
///        the input port of element 0 is "ldAddr_0_valid"
/// - 'type' is the type of each input port.
/// - 'numInputs' is the number of input ports in 'ports'.
///   'addInput' is called once per element of the variadic input,
///   with each call increasing 'numInputs' by 1.
///
/// Returns the position of each input port among the input ports.
static SmallVector<unsigned>
addVariadicInput(SmallVector<circt::hw::PortInfo> &ports, unsigned numElements,
                 StringRef prefix, StringRef suffix, Type type,
                 unsigned &numInputs) {
  SmallVector<unsigned> positions;
  for (unsigned i = 0; i < numElements; ++i) {
    std::string name = (prefix + std::to_string(i) + suffix).str();
    positions.push_back(addInput(ports, name, type, numInputs));
  }

  return positions;
}

/// Adds the output ports of a variadic output
/// to the list of ports of the top hw.module.
/// A variadic output is split into individual ports:
/// one output port for each element of the variadic output.
/// e.g. "ldData" has one element for each load port of the LSQ
///
/// - 'ports' is the list of ports.
/// - 'numElements' is the number of elements of the variadic output.
/// - The name of the output port of element i
///   is 'prefix', then i, then 'suffix'.
///   e.g. with 'prefix' "ldAddr_" and 'suffix' "_ready",
///        the output port of element 0 is "ldAddr_0_ready"
/// - 'type' is the type of each output port.
/// - 'numOutputs' is the number of output ports in 'ports'.
///   'addOutput' is called once per element of the variadic output,
///   with each call increasing 'numOutputs' by 1.
///
/// Returns the position of each output port among the output ports.
static SmallVector<unsigned>
addVariadicOutput(SmallVector<circt::hw::PortInfo> &ports, unsigned numElements,
                  StringRef prefix, StringRef suffix, Type type,
                  unsigned &numOutputs) {
  SmallVector<unsigned> positions;
  for (unsigned i = 0; i < numElements; ++i) {
    std::string name = (prefix + std::to_string(i) + suffix).str();
    positions.push_back(addOutput(ports, name, type, numOutputs));
  }

  return positions;
}

/// Banba uses an N-bit integer to represent an array of N 1-bit values,
/// including at the LSQ op's interface.
/// Dynamatic represents these as N separate 1-bit values,
/// including at the hw.module's interface.
/// This helper function converts from N 1-bit values to the N-bit integer,
/// to connect from the hw.module's inputs to the LSQ op's input.
/// e.g. the "ctrl_<i>_valid" input ports
///      become 'group_init_valid' of the LSQ operation
///
/// - 'values' stores the N 1-bit values.
///   'values[i]' is bit i of the N-bit integer.
/// - The conversion differs based on whether N=1 or N>1.
///   - With N=1, the single 1-bit value is already the 1-bit integer,
///     and we return the value without a conversion.
///   - With N>1, we convert to the N-bit integer
///     using a CIRCT comb.concat operation on the N 1-bit values.
static Value joinInputsToInt(OpBuilder &builder, Location loc,
                             ArrayRef<Value> values) {
  // comb.concat takes the most significant bit first.
  SmallVector<Value> mostSignificantFirst(values.rbegin(), values.rend());

  Value joined;
  if (mostSignificantFirst.size() == 1)
    joined = mostSignificantFirst.front();
  else
    joined = circt::comb::ConcatOp::create(builder, loc, mostSignificantFirst)
                 .getResult();

  return joined;
}

/// Banba uses an array of N elements to represent N W-bit values,
/// including at the LSQ op's interface.
/// Dynamatic represents these as N separate W-bit values,
/// including at the hw.module's interface.
/// This helper function converts from N W-bit values to the array,
/// to connect from the hw.module's inputs to the LSQ op's input.
/// e.g. the "ldAddr_<i>" input ports
///      become 'ld_port_addr' of the LSQ operation
///
/// - 'values' stores the N W-bit values.
///   'values[i]' is element i of the array.
/// - We convert to the array
///   using a CIRCT hw.array_create operation on the N W-bit values.
/// - We use a CIRCT hw.wire operation
///   to name the array 'name' in the SystemVerilog.
static Value joinInputsToArray(OpBuilder &builder, Location loc,
                               ArrayRef<Value> values, StringRef name) {
  // hw.array_create takes the element with the highest index first.
  SmallVector<Value> highestIndexFirst(values.rbegin(), values.rend());

  Value array =
      circt::hw::ArrayCreateOp::create(builder, loc, highestIndexFirst)
          .getResult();

  return circt::hw::WireOp::create(builder, loc, array, name).getResult();
}

/// Banba uses an N-bit integer to represent an array of N 1-bit values,
/// and an array of N elements to represent N W-bit values,
/// including at the LSQ op's interface.
/// Dynamatic represents these as N separate values,
/// including at the hw.module's interface.
/// This helper function converts
/// from the N-bit integer or the array to one of the N values,
/// to connect from the LSQ op's output to one of the hw.module's outputs.
/// e.g. bit i of 'group_init_ready' of the LSQ operation
///      becomes the "ctrl_<i>_ready" output port
///
/// - 'value' is the N-bit integer or the array.
/// - 'index' selects which of the N values we convert from.
/// - The conversion differs based on the type of 'value'.
///   - For an N-bit integer,
///     we use a CIRCT comb.extract operation to extract bit 'index'.
///   - For an array with N=1,
///     we use a CIRCT hw.bitcast operation
///     to cast the single-element array to an integer.
///   - For an array with N>1,
///     we use a CIRCT hw.array_get operation to get element 'index'.
static Value splitToOutputFromIntOrArray(OpBuilder &builder, Location loc,
                                         Value value, unsigned index) {
  Value part;
  if (isa<IntegerType>(value.getType())) {
    part = circt::comb::ExtractOp::create(builder, loc, value, index, 1)
               .getResult();
  } else {
    auto arrayType = cast<circt::hw::ArrayType>(value.getType());
    unsigned numElements = arrayType.getNumElements();

    if (numElements == 1) {
      part = circt::hw::BitcastOp::create(builder, loc,
                                          arrayType.getElementType(), value)
                 .getResult();
    } else {
      Value indexConstant = circt::hw::ConstantOp::create(
          builder, loc, APInt(llvm::Log2_32_Ceil(numElements), index));

      part = circt::hw::ArrayGetOp::create(builder, loc, value, indexConstant)
                 .getResult();
    }
  }

  return part;
}

OwningOpRef<ModuleOp>
banba::createTopModuleForBram(ArchConfigAttr archConfig,
                              KernelConfigAttr kernelConfig) {
  MLIRContext *context = archConfig.getContext();

  OwningOpRef<ModuleOp> modOp = ModuleOp::create(UnknownLoc::get(context));

  Types t(context);

  // The ports have the names that Dynamatic's netlist connects to.
  SmallVector<circt::hw::PortInfo> ports;
  unsigned numInputs = 0;
  unsigned numOutputs = 0;

  unsigned clkInput = addInput(ports, "clk", t.Clock(), numInputs);
  unsigned rstInput = addInput(ports, "rst", t.Int(1), numInputs);

  unsigned numGroups = kernelConfig.getNumGroups();

  SmallVector<unsigned> groupInitValidInputs = addVariadicInput(
      ports, numGroups, "ctrl_", "_valid", t.Int(1), numInputs);
  SmallVector<unsigned> groupInitReadyOutputs = addVariadicOutput(
      ports, numGroups, "ctrl_", "_ready", t.Int(1), numOutputs);

  unsigned numTopLdPorts = kernelConfig.getNumTopLdPorts();
  unsigned addrWidth = kernelConfig.getAddrWidth();
  unsigned dataWidth = kernelConfig.getDataWidth();

  SmallVector<unsigned> ldPortAddrInputs = addVariadicInput(
      ports, numTopLdPorts, "ldAddr_", "", t.Int(addrWidth), numInputs);
  SmallVector<unsigned> ldPortAddrValidInputs = addVariadicInput(
      ports, numTopLdPorts, "ldAddr_", "_valid", t.Int(1), numInputs);
  SmallVector<unsigned> ldPortAddrReadyOutputs = addVariadicOutput(
      ports, numTopLdPorts, "ldAddr_", "_ready", t.Int(1), numOutputs);

  SmallVector<unsigned> ldPortDataOutputs = addVariadicOutput(
      ports, numTopLdPorts, "ldData_", "", t.Int(dataWidth), numOutputs);
  SmallVector<unsigned> ldPortDataValidOutputs = addVariadicOutput(
      ports, numTopLdPorts, "ldData_", "_valid", t.Int(1), numOutputs);
  SmallVector<unsigned> ldPortDataReadyInputs = addVariadicInput(
      ports, numTopLdPorts, "ldData_", "_ready", t.Int(1), numInputs);

  unsigned numStPorts = kernelConfig.getNumStPorts();

  SmallVector<unsigned> stPortAddrInputs = addVariadicInput(
      ports, numStPorts, "stAddr_", "", t.Int(addrWidth), numInputs);
  SmallVector<unsigned> stPortAddrValidInputs = addVariadicInput(
      ports, numStPorts, "stAddr_", "_valid", t.Int(1), numInputs);
  SmallVector<unsigned> stPortAddrReadyOutputs = addVariadicOutput(
      ports, numStPorts, "stAddr_", "_ready", t.Int(1), numOutputs);

  SmallVector<unsigned> stPortDataInputs = addVariadicInput(
      ports, numStPorts, "stData_", "", t.Int(dataWidth), numInputs);
  SmallVector<unsigned> stPortDataValidInputs = addVariadicInput(
      ports, numStPorts, "stData_", "_valid", t.Int(1), numInputs);
  SmallVector<unsigned> stPortDataReadyOutputs = addVariadicOutput(
      ports, numStPorts, "stData_", "_ready", t.Int(1), numOutputs);

  // Connections to an inelastic BRAM.

  unsigned rdReqValidOutput = addOutput(ports, "loadEn", t.Int(1), numOutputs);
  unsigned rdReqAddrOutput =
      addOutput(ports, "loadAddr", t.Int(addrWidth), numOutputs);
  unsigned rdRespDataInput =
      addInput(ports, "loadData", t.Int(dataWidth), numInputs);

  unsigned wrReqValidOutput = addOutput(ports, "storeEn", t.Int(1), numOutputs);
  unsigned wrReqAddrOutput =
      addOutput(ports, "storeAddr", t.Int(addrWidth), numOutputs);
  unsigned wrReqDataOutput =
      addOutput(ports, "storeData", t.Int(dataWidth), numOutputs);

  // Memory control signals.

  unsigned memStartValidInput =
      addInput(ports, "memStart_valid", t.Int(1), numInputs);
  unsigned memStartReadyOutput =
      addOutput(ports, "memStart_ready", t.Int(1), numOutputs);

  unsigned ctrlEndValidInput =
      addInput(ports, "ctrlEnd_valid", t.Int(1), numInputs);
  unsigned ctrlEndReadyOutput =
      addOutput(ports, "ctrlEnd_ready", t.Int(1), numOutputs);

  unsigned memEndValidOutput =
      addOutput(ports, "memEnd_valid", t.Int(1), numOutputs);
  unsigned memEndReadyInput =
      addInput(ports, "memEnd_ready", t.Int(1), numInputs);

  OpBuilder builder(context);
  builder.setInsertionPointToEnd(modOp->getBody());

  Location loc = builder.getUnknownLoc();

  circt::hw::HWModuleOp topModule = circt::hw::HWModuleOp::create(
      builder, loc, builder.getStringAttr(kernelConfig.getName()),
      circt::hw::ModulePortInfo(ports));

  setSvFileSuffix(topModule, "top");

  Block *topBody = topModule.getBodyBlock();

  // Set the builder insertion point
  // to the (currently operand-less) hw.output op of the hw.module.
  builder.setInsertionPoint(topBody->getTerminator());

  // 'inputIndicesToValues' converts the block arg indices of input ports
  // to the MLIR values of the input ports.
  auto inputIndicesToValues = [&](ArrayRef<unsigned> blockArgIndices) {
    SmallVector<Value> values;
    for (unsigned blockArgIndex : blockArgIndices)
      values.push_back(topBody->getArgument(blockArgIndex));

    return values;
  };

  // Short forms of 'joinInputsToInt' and 'joinInputsToArray',
  // which pass 'builder' and 'loc'.
  auto joinToInt = [&](ArrayRef<Value> values) {
    return joinInputsToInt(builder, loc, values);
  };
  auto joinToArray = [&](ArrayRef<Value> values, StringRef name) {
    return joinInputsToArray(builder, loc, values, name);
  };

  // 'getCirctZero' creates a constant 0 of 'bitwidth' bits,
  // as a CIRCT hw.constant operation.
  auto getCirctZero = [&](unsigned bitwidth) {
    return circt::hw::ConstantOp::create(builder, loc, APInt(bitwidth, 0))
        .getResult();
  };

  // We create a placeholder of the expected type
  // for each input of the LSQ operation,
  // so that the LSQ operation can be created before its inputs exist.
  // The named drivers of the LSQ operation
  // replace each placeholder with the value of the input.
  SmallVector<Value> lsqPlaceholders;
  for (Type type : LsqOp::getExpectedOperandTypes(archConfig, kernelConfig))
    lsqPlaceholders.push_back(
        PlaceholderOp::create(builder, loc, type).getValue());

  // The LSQ op builder takes the two config attributes
  // through a properties object.
  LsqOp::Properties properties;
  properties.arch = archConfig;
  properties.kernel = kernelConfig;

  LsqOp lsqOp = LsqOp::create(
      builder, loc, LsqOp::getExpectedResultTypes(archConfig, kernelConfig),
      lsqPlaceholders, properties);

  lsqOp.constructRegion();

  Value clk = topBody->getArgument(clkInput);
  Value rst = topBody->getArgument(rstInput);

  BramHandshakeOp bramHandshake = BramHandshakeOp::create(
      builder, loc,
      BramHandshakeOp::getExpectedResultTypes(archConfig, kernelConfig),
      clk,                    // clk
      rst,                    // rst
      lsqOp.getRdReqValid(),  // rd_req_valid
      lsqOp.getRdReqId(),     // rd_req_id
      lsqOp.getWrReqValid()); // wr_req_valid

  bramHandshake.constructRegion();

  Value groupInitValid = joinToInt(inputIndicesToValues(groupInitValidInputs));

  MemoryControlFsmOp memoryControlFsm = MemoryControlFsmOp::create(
      builder, loc,
      MemoryControlFsmOp::getExpectedResultTypes(archConfig, kernelConfig),
      clk,                                      // clk
      rst,                                      // rst
      groupInitValid,                           // group_init_valid
      topBody->getArgument(memStartValidInput), // mem_start_valid
      topBody->getArgument(ctrlEndValidInput),  // ctrl_end_valid
      topBody->getArgument(memEndReadyInput),   // mem_end_ready
      lsqOp.getEmpty());                        // lsq_empty

  memoryControlFsm.constructRegion();

  lsqOp.driveClk(clk);
  lsqOp.driveRst(rst);

  lsqOp.driveGroupInitValid(groupInitValid);

  lsqOp.driveRdReqReady(bramHandshake.getRdReqReady());
  lsqOp.driveRdRespValid(bramHandshake.getRdRespValid());
  lsqOp.driveRdRespId(bramHandshake.getRdRespId());
  lsqOp.driveRdRespData(topBody->getArgument(rdRespDataInput));

  lsqOp.driveWrReqReady(bramHandshake.getWrReqReady());
  lsqOp.driveWrRespValid(bramHandshake.getWrRespValid());

  // 'outputs' holds the value of each output port,
  // at the position of the output port.
  SmallVector<Value> outputs(numOutputs);

  // Short form of 'splitToOutputFromIntOrArray',
  // which passes 'builder' and 'loc'.
  auto splitToOutput = [&](Value value, unsigned index) {
    return splitToOutputFromIntOrArray(builder, loc, value, index);
  };

  for (unsigned i = 0; i < numGroups; ++i)
    outputs[groupInitReadyOutputs[i]] =
        splitToOutput(lsqOp.getGroupInitReady(), i);

  SmallVector<Value> ldPortAddrs;
  SmallVector<Value> ldPortAddrValids;

  for (unsigned i = 0; i < numTopLdPorts; ++i) {
    Value ldPortAddr = topBody->getArgument(ldPortAddrInputs[i]);
    Value ldPortAddrValid = topBody->getArgument(ldPortAddrValidInputs[i]);
    Value ldPortAddrReady = splitToOutput(lsqOp.getLdPortAddrReady(), i);

    int32_t depth = archConfig.getLdPortAddrFifoDepths()[i];

    if (depth == 0) {
      ldPortAddrs.push_back(ldPortAddr);
      ldPortAddrValids.push_back(ldPortAddrValid);
      outputs[ldPortAddrReadyOutputs[i]] = ldPortAddrReady;
    } else {
      FifoBreakROp fifoBreakR =
          FifoBreakROp::create(builder, loc,
                               clk,             // clk
                               rst,             // rst
                               ldPortAddr,      // ins
                               ldPortAddrValid, // ins_valid
                               ldPortAddrReady, // outs_ready
                               depth);          // depth

      fifoBreakR.constructRegion();
      setSvFileSuffix(fifoBreakR, "port_fifos");

      ldPortAddrs.push_back(fifoBreakR.getOuts());
      ldPortAddrValids.push_back(fifoBreakR.getOutsValid());
      outputs[ldPortAddrReadyOutputs[i]] = fifoBreakR.getInsReady();
    }
  }

  // With no load connected to the LSQ,
  // the LSQ operation still has one load port.
  // We drive each input of that load port with 0.
  if (numTopLdPorts == 0) {
    ldPortAddrs.push_back(getCirctZero(addrWidth));
    ldPortAddrValids.push_back(getCirctZero(1));
  }

  lsqOp.driveLdPortAddr(joinToArray(ldPortAddrs, "ld_port_addr"));
  lsqOp.driveLdPortAddrValid(joinToInt(ldPortAddrValids));

  SmallVector<Value> ldPortDataReadys;

  for (unsigned i = 0; i < numTopLdPorts; ++i) {
    Value ldPortData = splitToOutput(lsqOp.getLdPortData(), i);
    Value ldPortDataValid = splitToOutput(lsqOp.getLdPortDataValid(), i);
    Value ldPortDataReady = topBody->getArgument(ldPortDataReadyInputs[i]);

    int32_t depth = archConfig.getLdPortDataFifoDepths()[i];

    if (depth == 0) {
      outputs[ldPortDataOutputs[i]] = ldPortData;
      outputs[ldPortDataValidOutputs[i]] = ldPortDataValid;
      ldPortDataReadys.push_back(ldPortDataReady);
    } else {
      FifoBreakROp fifoBreakR =
          FifoBreakROp::create(builder, loc,
                               clk,             // clk
                               rst,             // rst
                               ldPortData,      // ins
                               ldPortDataValid, // ins_valid
                               ldPortDataReady, // outs_ready
                               depth);          // depth

      fifoBreakR.constructRegion();
      setSvFileSuffix(fifoBreakR, "port_fifos");

      outputs[ldPortDataOutputs[i]] = fifoBreakR.getOuts();
      outputs[ldPortDataValidOutputs[i]] = fifoBreakR.getOutsValid();
      ldPortDataReadys.push_back(fifoBreakR.getInsReady());
    }
  }

  // With no load connected to the LSQ,
  // the LSQ operation still has one load port.
  // We drive the data ready of that load port with 0.
  if (numTopLdPorts == 0)
    ldPortDataReadys.push_back(getCirctZero(1));

  lsqOp.driveLdPortDataReady(joinToInt(ldPortDataReadys));

  SmallVector<Value> stPortAddrs;
  SmallVector<Value> stPortAddrValids;

  for (unsigned i = 0; i < numStPorts; ++i) {
    Value stPortAddr = topBody->getArgument(stPortAddrInputs[i]);
    Value stPortAddrValid = topBody->getArgument(stPortAddrValidInputs[i]);
    Value stPortAddrReady = splitToOutput(lsqOp.getStPortAddrReady(), i);

    int32_t depth = archConfig.getStPortAddrFifoDepths()[i];

    if (depth == 0) {
      stPortAddrs.push_back(stPortAddr);
      stPortAddrValids.push_back(stPortAddrValid);
      outputs[stPortAddrReadyOutputs[i]] = stPortAddrReady;
    } else {
      FifoBreakROp fifoBreakR =
          FifoBreakROp::create(builder, loc,
                               clk,             // clk
                               rst,             // rst
                               stPortAddr,      // ins
                               stPortAddrValid, // ins_valid
                               stPortAddrReady, // outs_ready
                               depth);          // depth

      fifoBreakR.constructRegion();
      setSvFileSuffix(fifoBreakR, "port_fifos");

      stPortAddrs.push_back(fifoBreakR.getOuts());
      stPortAddrValids.push_back(fifoBreakR.getOutsValid());
      outputs[stPortAddrReadyOutputs[i]] = fifoBreakR.getInsReady();
    }
  }

  lsqOp.driveStPortAddr(joinToArray(stPortAddrs, "st_port_addr"));
  lsqOp.driveStPortAddrValid(joinToInt(stPortAddrValids));

  SmallVector<Value> stPortDatas;
  SmallVector<Value> stPortDataValids;

  for (unsigned i = 0; i < numStPorts; ++i) {
    Value stPortData = topBody->getArgument(stPortDataInputs[i]);
    Value stPortDataValid = topBody->getArgument(stPortDataValidInputs[i]);
    Value stPortDataReady = splitToOutput(lsqOp.getStPortDataReady(), i);

    int32_t depth = archConfig.getStPortDataFifoDepths()[i];

    if (depth == 0) {
      stPortDatas.push_back(stPortData);
      stPortDataValids.push_back(stPortDataValid);
      outputs[stPortDataReadyOutputs[i]] = stPortDataReady;
    } else {
      FifoBreakROp fifoBreakR =
          FifoBreakROp::create(builder, loc,
                               clk,             // clk
                               rst,             // rst
                               stPortData,      // ins
                               stPortDataValid, // ins_valid
                               stPortDataReady, // outs_ready
                               depth);          // depth

      fifoBreakR.constructRegion();
      setSvFileSuffix(fifoBreakR, "port_fifos");

      stPortDatas.push_back(fifoBreakR.getOuts());
      stPortDataValids.push_back(fifoBreakR.getOutsValid());
      outputs[stPortDataReadyOutputs[i]] = fifoBreakR.getInsReady();
    }
  }

  lsqOp.driveStPortData(joinToArray(stPortDatas, "st_port_data"));
  lsqOp.driveStPortDataValid(joinToInt(stPortDataValids));

  outputs[rdReqValidOutput] = lsqOp.getRdReqValid();
  outputs[rdReqAddrOutput] = lsqOp.getRdReqAddr();

  outputs[wrReqValidOutput] = lsqOp.getWrReqValid();
  outputs[wrReqAddrOutput] = lsqOp.getWrReqAddr();
  outputs[wrReqDataOutput] = lsqOp.getWrReqData();

  outputs[memStartReadyOutput] = memoryControlFsm.getMemStartReady();
  outputs[ctrlEndReadyOutput] = memoryControlFsm.getCtrlEndReady();
  outputs[memEndValidOutput] = memoryControlFsm.getMemEndValid();

  // The hw.output of 'topBody' takes 'outputs' as its inputs.
  topBody->getTerminator()->setOperands(outputs);

  return modOp;
}

OwningOpRef<ModuleOp>
banba::createTopModuleForMC(ArchConfigAttr archConfig,
                            KernelConfigAttr kernelConfig) {
  MLIRContext *context = archConfig.getContext();

  OwningOpRef<ModuleOp> modOp = ModuleOp::create(UnknownLoc::get(context));

  Types t(context);

  // The ports have the names that Dynamatic's netlist connects to.
  SmallVector<circt::hw::PortInfo> ports;
  unsigned numInputs = 0;
  unsigned numOutputs = 0;

  unsigned clkInput = addInput(ports, "clk", t.Clock(), numInputs);
  unsigned rstInput = addInput(ports, "rst", t.Int(1), numInputs);

  unsigned numGroups = kernelConfig.getNumGroups();

  SmallVector<unsigned> groupInitValidInputs = addVariadicInput(
      ports, numGroups, "ctrl_", "_valid", t.Int(1), numInputs);
  SmallVector<unsigned> groupInitReadyOutputs = addVariadicOutput(
      ports, numGroups, "ctrl_", "_ready", t.Int(1), numOutputs);

  unsigned numTopLdPorts = kernelConfig.getNumTopLdPorts();
  unsigned addrWidth = kernelConfig.getAddrWidth();
  unsigned dataWidth = kernelConfig.getDataWidth();

  SmallVector<unsigned> ldPortAddrInputs = addVariadicInput(
      ports, numTopLdPorts, "ldAddr_", "", t.Int(addrWidth), numInputs);
  SmallVector<unsigned> ldPortAddrValidInputs = addVariadicInput(
      ports, numTopLdPorts, "ldAddr_", "_valid", t.Int(1), numInputs);
  SmallVector<unsigned> ldPortAddrReadyOutputs = addVariadicOutput(
      ports, numTopLdPorts, "ldAddr_", "_ready", t.Int(1), numOutputs);

  SmallVector<unsigned> ldPortDataOutputs = addVariadicOutput(
      ports, numTopLdPorts, "ldData_", "", t.Int(dataWidth), numOutputs);
  SmallVector<unsigned> ldPortDataValidOutputs = addVariadicOutput(
      ports, numTopLdPorts, "ldData_", "_valid", t.Int(1), numOutputs);
  SmallVector<unsigned> ldPortDataReadyInputs = addVariadicInput(
      ports, numTopLdPorts, "ldData_", "_ready", t.Int(1), numInputs);

  unsigned numStPorts = kernelConfig.getNumStPorts();

  SmallVector<unsigned> stPortAddrInputs = addVariadicInput(
      ports, numStPorts, "stAddr_", "", t.Int(addrWidth), numInputs);
  SmallVector<unsigned> stPortAddrValidInputs = addVariadicInput(
      ports, numStPorts, "stAddr_", "_valid", t.Int(1), numInputs);
  SmallVector<unsigned> stPortAddrReadyOutputs = addVariadicOutput(
      ports, numStPorts, "stAddr_", "_ready", t.Int(1), numOutputs);

  SmallVector<unsigned> stPortDataInputs = addVariadicInput(
      ports, numStPorts, "stData_", "", t.Int(dataWidth), numInputs);
  SmallVector<unsigned> stPortDataValidInputs = addVariadicInput(
      ports, numStPorts, "stData_", "_valid", t.Int(1), numInputs);
  SmallVector<unsigned> stPortDataReadyOutputs = addVariadicOutput(
      ports, numStPorts, "stData_", "_ready", t.Int(1), numOutputs);

  // Connections to a memory controller.

  unsigned rdReqAddrOutput =
      addOutput(ports, "ldAddrToMC", t.Int(addrWidth), numOutputs);
  unsigned rdReqValidOutput =
      addOutput(ports, "ldAddrToMC_valid", t.Int(1), numOutputs);
  unsigned rdReqReadyInput =
      addInput(ports, "ldAddrToMC_ready", t.Int(1), numInputs);

  unsigned rdRespDataInput =
      addInput(ports, "ldDataFromMC", t.Int(dataWidth), numInputs);
  unsigned rdRespValidInput =
      addInput(ports, "ldDataFromMC_valid", t.Int(1), numInputs);
  unsigned rdRespReadyOutput =
      addOutput(ports, "ldDataFromMC_ready", t.Int(1), numOutputs);

  unsigned wrReqAddrOutput =
      addOutput(ports, "stAddrToMC", t.Int(addrWidth), numOutputs);
  unsigned wrReqAddrValidOutput =
      addOutput(ports, "stAddrToMC_valid", t.Int(1), numOutputs);
  unsigned wrReqAddrReadyInput =
      addInput(ports, "stAddrToMC_ready", t.Int(1), numInputs);

  unsigned wrReqDataOutput =
      addOutput(ports, "stDataToMC", t.Int(dataWidth), numOutputs);
  unsigned wrReqDataValidOutput =
      addOutput(ports, "stDataToMC_valid", t.Int(1), numOutputs);
  unsigned wrReqDataReadyInput =
      addInput(ports, "stDataToMC_ready", t.Int(1), numInputs);

  OpBuilder builder(context);
  builder.setInsertionPointToEnd(modOp->getBody());

  Location loc = builder.getUnknownLoc();

  circt::hw::HWModuleOp topModule = circt::hw::HWModuleOp::create(
      builder, loc, builder.getStringAttr(kernelConfig.getName()),
      circt::hw::ModulePortInfo(ports));

  setSvFileSuffix(topModule, "top");

  Block *topBody = topModule.getBodyBlock();

  // Set the builder insertion point
  // to the (currently operand-less) hw.output op of the hw.module.
  builder.setInsertionPoint(topBody->getTerminator());

  // 'inputIndicesToValues' converts the block arg indices of input ports
  // to the MLIR values of the input ports.
  auto inputIndicesToValues = [&](ArrayRef<unsigned> blockArgIndices) {
    SmallVector<Value> values;
    for (unsigned blockArgIndex : blockArgIndices)
      values.push_back(topBody->getArgument(blockArgIndex));

    return values;
  };

  // Short forms of 'joinInputsToInt' and 'joinInputsToArray',
  // which pass 'builder' and 'loc'.
  auto joinToInt = [&](ArrayRef<Value> values) {
    return joinInputsToInt(builder, loc, values);
  };
  auto joinToArray = [&](ArrayRef<Value> values, StringRef name) {
    return joinInputsToArray(builder, loc, values, name);
  };

  // 'getCirctZero' creates a constant 0 of 'bitwidth' bits,
  // as a CIRCT hw.constant operation.
  auto getCirctZero = [&](unsigned bitwidth) {
    return circt::hw::ConstantOp::create(builder, loc, APInt(bitwidth, 0))
        .getResult();
  };

  // We create a placeholder of the expected type
  // for each input of the LSQ operation,
  // so that the LSQ operation can be created before its inputs exist.
  // The named drivers of the LSQ operation
  // replace each placeholder with the value of the input.
  SmallVector<Value> lsqPlaceholders;
  for (Type type : LsqOp::getExpectedOperandTypes(archConfig, kernelConfig))
    lsqPlaceholders.push_back(
        PlaceholderOp::create(builder, loc, type).getValue());

  // The LSQ op builder takes the two config attributes
  // through a properties object.
  LsqOp::Properties properties;
  properties.arch = archConfig;
  properties.kernel = kernelConfig;

  LsqOp lsqOp = LsqOp::create(
      builder, loc, LsqOp::getExpectedResultTypes(archConfig, kernelConfig),
      lsqPlaceholders, properties);

  lsqOp.constructRegion();

  Value clk = topBody->getArgument(clkInput);
  Value rst = topBody->getArgument(rstInput);

  McHandshakeOp mcHandshake = McHandshakeOp::create(
      builder, loc,
      McHandshakeOp::getExpectedResultTypes(archConfig, kernelConfig),
      clk,                                        // clk
      rst,                                        // rst
      lsqOp.getRdReqId(),                         // rd_req_id
      lsqOp.getWrReqValid(),                      // wr_req_valid
      topBody->getArgument(wrReqAddrReadyInput),  // wr_req_addr_ready
      topBody->getArgument(wrReqDataReadyInput)); // wr_req_data_ready

  mcHandshake.constructRegion();

  lsqOp.driveClk(clk);
  lsqOp.driveRst(rst);

  lsqOp.driveGroupInitValid(
      joinToInt(inputIndicesToValues(groupInitValidInputs)));

  lsqOp.driveRdReqReady(topBody->getArgument(rdReqReadyInput));
  lsqOp.driveRdRespValid(topBody->getArgument(rdRespValidInput));
  lsqOp.driveRdRespId(mcHandshake.getRdRespId());
  lsqOp.driveRdRespData(topBody->getArgument(rdRespDataInput));

  lsqOp.driveWrReqReady(mcHandshake.getWrReqReady());
  lsqOp.driveWrRespValid(mcHandshake.getWrRespValid());

  // 'outputs' holds the value of each output port,
  // at the position of the output port.
  SmallVector<Value> outputs(numOutputs);

  // Short form of 'splitToOutputFromIntOrArray',
  // which passes 'builder' and 'loc'.
  auto splitToOutput = [&](Value value, unsigned index) {
    return splitToOutputFromIntOrArray(builder, loc, value, index);
  };

  for (unsigned i = 0; i < numGroups; ++i)
    outputs[groupInitReadyOutputs[i]] =
        splitToOutput(lsqOp.getGroupInitReady(), i);

  SmallVector<Value> ldPortAddrs;
  SmallVector<Value> ldPortAddrValids;

  for (unsigned i = 0; i < numTopLdPorts; ++i) {
    Value ldPortAddr = topBody->getArgument(ldPortAddrInputs[i]);
    Value ldPortAddrValid = topBody->getArgument(ldPortAddrValidInputs[i]);
    Value ldPortAddrReady = splitToOutput(lsqOp.getLdPortAddrReady(), i);

    int32_t depth = archConfig.getLdPortAddrFifoDepths()[i];

    if (depth == 0) {
      ldPortAddrs.push_back(ldPortAddr);
      ldPortAddrValids.push_back(ldPortAddrValid);
      outputs[ldPortAddrReadyOutputs[i]] = ldPortAddrReady;
    } else {
      FifoBreakROp fifoBreakR =
          FifoBreakROp::create(builder, loc,
                               clk,             // clk
                               rst,             // rst
                               ldPortAddr,      // ins
                               ldPortAddrValid, // ins_valid
                               ldPortAddrReady, // outs_ready
                               depth);          // depth

      fifoBreakR.constructRegion();
      setSvFileSuffix(fifoBreakR, "port_fifos");

      ldPortAddrs.push_back(fifoBreakR.getOuts());
      ldPortAddrValids.push_back(fifoBreakR.getOutsValid());
      outputs[ldPortAddrReadyOutputs[i]] = fifoBreakR.getInsReady();
    }
  }

  // With no load connected to the LSQ,
  // the LSQ operation still has one load port.
  // We drive each input of that load port with 0.
  if (numTopLdPorts == 0) {
    ldPortAddrs.push_back(getCirctZero(addrWidth));
    ldPortAddrValids.push_back(getCirctZero(1));
  }

  lsqOp.driveLdPortAddr(joinToArray(ldPortAddrs, "ld_port_addr"));
  lsqOp.driveLdPortAddrValid(joinToInt(ldPortAddrValids));

  SmallVector<Value> ldPortDataReadys;

  for (unsigned i = 0; i < numTopLdPorts; ++i) {
    Value ldPortData = splitToOutput(lsqOp.getLdPortData(), i);
    Value ldPortDataValid = splitToOutput(lsqOp.getLdPortDataValid(), i);
    Value ldPortDataReady = topBody->getArgument(ldPortDataReadyInputs[i]);

    int32_t depth = archConfig.getLdPortDataFifoDepths()[i];

    if (depth == 0) {
      outputs[ldPortDataOutputs[i]] = ldPortData;
      outputs[ldPortDataValidOutputs[i]] = ldPortDataValid;
      ldPortDataReadys.push_back(ldPortDataReady);
    } else {
      FifoBreakROp fifoBreakR =
          FifoBreakROp::create(builder, loc,
                               clk,             // clk
                               rst,             // rst
                               ldPortData,      // ins
                               ldPortDataValid, // ins_valid
                               ldPortDataReady, // outs_ready
                               depth);          // depth

      fifoBreakR.constructRegion();
      setSvFileSuffix(fifoBreakR, "port_fifos");

      outputs[ldPortDataOutputs[i]] = fifoBreakR.getOuts();
      outputs[ldPortDataValidOutputs[i]] = fifoBreakR.getOutsValid();
      ldPortDataReadys.push_back(fifoBreakR.getInsReady());
    }
  }

  // With no load connected to the LSQ,
  // the LSQ operation still has one load port.
  // We drive the data ready of that load port with 0.
  if (numTopLdPorts == 0)
    ldPortDataReadys.push_back(getCirctZero(1));

  lsqOp.driveLdPortDataReady(joinToInt(ldPortDataReadys));

  SmallVector<Value> stPortAddrs;
  SmallVector<Value> stPortAddrValids;

  for (unsigned i = 0; i < numStPorts; ++i) {
    Value stPortAddr = topBody->getArgument(stPortAddrInputs[i]);
    Value stPortAddrValid = topBody->getArgument(stPortAddrValidInputs[i]);
    Value stPortAddrReady = splitToOutput(lsqOp.getStPortAddrReady(), i);

    int32_t depth = archConfig.getStPortAddrFifoDepths()[i];

    if (depth == 0) {
      stPortAddrs.push_back(stPortAddr);
      stPortAddrValids.push_back(stPortAddrValid);
      outputs[stPortAddrReadyOutputs[i]] = stPortAddrReady;
    } else {
      FifoBreakROp fifoBreakR =
          FifoBreakROp::create(builder, loc,
                               clk,             // clk
                               rst,             // rst
                               stPortAddr,      // ins
                               stPortAddrValid, // ins_valid
                               stPortAddrReady, // outs_ready
                               depth);          // depth

      fifoBreakR.constructRegion();
      setSvFileSuffix(fifoBreakR, "port_fifos");

      stPortAddrs.push_back(fifoBreakR.getOuts());
      stPortAddrValids.push_back(fifoBreakR.getOutsValid());
      outputs[stPortAddrReadyOutputs[i]] = fifoBreakR.getInsReady();
    }
  }

  lsqOp.driveStPortAddr(joinToArray(stPortAddrs, "st_port_addr"));
  lsqOp.driveStPortAddrValid(joinToInt(stPortAddrValids));

  SmallVector<Value> stPortDatas;
  SmallVector<Value> stPortDataValids;

  for (unsigned i = 0; i < numStPorts; ++i) {
    Value stPortData = topBody->getArgument(stPortDataInputs[i]);
    Value stPortDataValid = topBody->getArgument(stPortDataValidInputs[i]);
    Value stPortDataReady = splitToOutput(lsqOp.getStPortDataReady(), i);

    int32_t depth = archConfig.getStPortDataFifoDepths()[i];

    if (depth == 0) {
      stPortDatas.push_back(stPortData);
      stPortDataValids.push_back(stPortDataValid);
      outputs[stPortDataReadyOutputs[i]] = stPortDataReady;
    } else {
      FifoBreakROp fifoBreakR =
          FifoBreakROp::create(builder, loc,
                               clk,             // clk
                               rst,             // rst
                               stPortData,      // ins
                               stPortDataValid, // ins_valid
                               stPortDataReady, // outs_ready
                               depth);          // depth

      fifoBreakR.constructRegion();
      setSvFileSuffix(fifoBreakR, "port_fifos");

      stPortDatas.push_back(fifoBreakR.getOuts());
      stPortDataValids.push_back(fifoBreakR.getOutsValid());
      outputs[stPortDataReadyOutputs[i]] = fifoBreakR.getInsReady();
    }
  }

  lsqOp.driveStPortData(joinToArray(stPortDatas, "st_port_data"));
  lsqOp.driveStPortDataValid(joinToInt(stPortDataValids));

  outputs[rdReqAddrOutput] = lsqOp.getRdReqAddr();
  outputs[rdReqValidOutput] = lsqOp.getRdReqValid();

  outputs[rdRespReadyOutput] = lsqOp.getRdRespReady();

  // The memory controller takes the address and the data of a write request
  // on two separate channels.
  // Both channels carry the valid of the write request.
  outputs[wrReqAddrOutput] = lsqOp.getWrReqAddr();
  outputs[wrReqAddrValidOutput] = lsqOp.getWrReqValid();

  outputs[wrReqDataOutput] = lsqOp.getWrReqData();
  outputs[wrReqDataValidOutput] = lsqOp.getWrReqValid();

  // The hw.output of 'topBody' takes 'outputs' as its inputs.
  topBody->getTerminator()->setOperands(outputs);

  return modOp;
}

OwningOpRef<ModuleOp> banba::createTopModule(ArchConfigAttr archConfig,
                                             KernelConfigAttr kernelConfig) {
  // An LSQ connects either to an elastic memory controller
  // or to an inelastic BRAM.
  // The interface of the top hw.module differs
  // depending on what the LSQ is connected to.
  if (kernelConfig.getConnectsToMC())
    return createTopModuleForMC(archConfig, kernelConfig);
  else
    return createTopModuleForBram(archConfig, kernelConfig);
}
