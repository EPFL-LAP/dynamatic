#include "BanbaDialect.h"
#include "BanbaSugar.h"

using namespace banba;

void shared::LoadReturnOp::constructRegion() {
  BanbaSugarScope scope(getOperation());

  setModComment(getOperation(), ModComment);
  setSvFileSuffix(getOperation(), "load_return");

  KernelConfigAttr kernelConfig = BanbaSugarScope::getKernelConfig();
  unsigned dataWidth = kernelConfig.getDataWidth();
  unsigned ldPortIdxWidth = kernelConfig.getLdPortIdxWidth();
  unsigned numLdPorts = kernelConfig.getNumLdPorts();

  BanbaValue rdRespValid = getRdRespValid();
  BanbaValue rdRespId = getRdRespId();
  BanbaValue rdRespData = getRdRespData();

  BanbaSugar::comment(
      {"We pass both the data and the id from the read response",
       "through the prevent-drop FIFO, as one concatenated value.",
       "The data is the loaded data from the memory,",
       "and the id is the index of the load port to return that data to.",
       "This is because we passed the load port index",
       "as the id of the original read request."});
  BanbaValue rdResp = BanbaSugar::createNamedWire(
      BanbaSugar::concatToInt({rdRespData, rdRespId}), "rd_resp");

  // A placeholder for the 'outs_ready' input of the prevent-drop FIFO.
  // We replace the placeholder below, once the FIFO is created.
  PlaceholderOp fifoOutsReady = PlaceholderOp::create(
      BanbaSugarScope::getBuilder(), BanbaSugarScope::getLoc(),
      BanbaSugarScope::getBuilder().getI1Type());

  FifoBreakROp preventDropFifo =
      BanbaSugar::createOp<FifoBreakROp>(getClk(),                 // clk
                                         getRst(),                 // rst
                                         rdResp,                   // ins
                                         rdRespValid,              // ins_valid
                                         fifoOutsReady.getValue(), // outs_ready
                                         2);                       // depth

  BanbaValue wholeRdRespFromFifo = BanbaSugar::createNamedWire(
      preventDropFifo.getOuts(), "whole_rd_resp_from_fifo");

  BanbaValue rdRespDataFromFifo = BanbaSugar::createNamedWire(
      BanbaSugar::trunc(wholeRdRespFromFifo, dataWidth),
      "rd_resp_data_from_fifo");

  BanbaValue rdRespIdFromFifo = BanbaSugar::createNamedWire(
      BanbaSugar::extract(wholeRdRespFromFifo, // value
                          dataWidth,           // lowBit
                          ldPortIdxWidth),     // bitwidth
      "rd_resp_id_from_fifo");

  BanbaSugar::comment({"We send the data from the FIFO to each load port,",
                       "and we send a valid only to the load port",
                       "that the id from the FIFO specifies."});

  // The constructor of SmallVector makes 'numLdPorts' copies
  // of 'rdRespDataFromFifo'.
  SmallVector<Value> ldPortData(numLdPorts, rdRespDataFromFifo);

  driveLdPortData(BanbaSugar::createNamedWire(
      BanbaSugar::concatToArray(ldPortData), "ld_port_data"));

  BanbaValue rdRespValidFromFifo = BanbaSugar::createNamedWire(
      preventDropFifo.getOutsValid(), "rd_resp_valid_from_fifo");

  SmallVector<Value> ldPortDataValidBits;
  for (unsigned i = 0; i < numLdPorts; ++i) {
    BanbaValue idIsThisPort = rdRespIdFromFifo == BanbaValue(i, ldPortIdxWidth);

    ldPortDataValidBits.push_back(rdRespValidFromFifo & idIsThisPort);
  }

  driveLdPortDataValid(BanbaSugar::createNamedWire(
      BanbaSugar::concatToInt(ldPortDataValidBits), "ld_port_data_valid"));

  BanbaValue ldPortDataReady = getLdPortDataReady();

  BanbaSugar::comment({"We give the FIFO the ready of the load port",
                       "that the read response is returned to."});

  // The output of the FIFO now exists,
  // so we replace the placeholder with the real 'outs_ready'.
  fifoOutsReady.replaceWith(BanbaSugar::createNamedWire(
      ldPortDataReady[rdRespIdFromFifo], "ld_port_ready_for_fifo"));

  drivePreventDropFifoEmpty(preventDropFifo.getEmpty());
}
