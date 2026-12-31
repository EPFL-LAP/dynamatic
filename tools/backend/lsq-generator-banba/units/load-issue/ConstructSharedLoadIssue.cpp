#include "BanbaDialect.h"
#include "BanbaSugar.h"

using namespace banba;

void shared::LoadIssueOp::constructRegion() {
  BanbaSugarScope scope(getOperation());

  setModComment(getOperation(), ModComment);
  setSvFileSuffix(getOperation(), "load_issue");

  BanbaValue rdRespValid = getRdRespValid();

  BanbaSugar::comment("---- Declaring ld_outstanding ----");

  BanbaReg ldOutstandingReg =
      BanbaSugar::createReg(getClk(),          // clk
                            getRst(),          // rst
                            BanbaValue(0, 1),  // resetValue
                            "ld_outstanding"); // name

  BanbaValue ldOutstanding = ldOutstandingReg.getValue();

  BanbaSugar::comment("---- Finished declaring ld_outstanding ----");

  BanbaSugar::comment("---- Deciding whether a load can be issued ----");

  BanbaSugar::comment({"A load is no longer outstanding",
                       "in the cycle that its read response arrives."});
  BanbaValue noLdOutstanding = BanbaSugar::createNamedWire(
      ~ldOutstanding | rdRespValid, "no_ld_outstanding");

  BanbaValue provenNoRawViols = getProvenNoRawViols();
  BanbaValue preventDropFifoEmpty = getPreventDropFifoEmpty();
  BanbaValue ldAddrValid = getLdAddrValid();
  BanbaValue ldIsAllocated = getLdIsAllocated();

  BanbaSugar::comment(
      {"A load can be issued only if:", "1) the load is known not to cause",
       "   a read-after-write (RAW) violation,",
       "2) there is no outstanding load,", "3) the prevent-drop FIFO is empty,",
       "4) the address of the load is valid,",
       "5) the load entry is allocated."});
  BanbaValue rdReqValid = BanbaSugar::createNamedWire(
      provenNoRawViols & noLdOutstanding & preventDropFifoEmpty & ldAddrValid &
          ldIsAllocated,
      "rd_req_valid");

  BanbaSugar::comment(
      "---- Finished deciding whether a load can be issued ----");

  BanbaValue rdReqReady = getRdReqReady();

  BanbaSugar::comment(
      "The load is issued when the memory accepts the read request.");
  BanbaValue ldIssueTransfer =
      BanbaSugar::createNamedWire(rdReqValid & rdReqReady, "ld_issue_transfer");

  BanbaSugar::comment("---- Updating ld_outstanding ----");

  BanbaSugar::comment(
      {"A load becomes outstanding when it issues,",
       "and stays outstanding until its read response arrives."});
  ldOutstandingReg.driveNext(ldIssueTransfer | (ldOutstanding & ~rdRespValid));

  BanbaSugar::comment("---- Finished updating ld_outstanding ----");

  BanbaSugar::comment("---- Updating outstanding_ld_addr ----");

  unsigned addrWidth = BanbaSugarScope::getKernelConfig().getAddrWidth();

  BanbaReg outstandingLdAddrReg =
      BanbaSugar::createReg(getClk(),                 // clk
                            getRst(),                 // rst
                            BanbaValue(0, addrWidth), // resetValue
                            "outstanding_ld_addr");   // name

  BanbaValue outstandingLdAddr = outstandingLdAddrReg.getValue();

  BanbaSugar::comment({"outstanding_ld_addr takes the address of a load",
                       "when the load is issued."});
  outstandingLdAddrReg.driveNext(
      BanbaSugar::select(ldIssueTransfer, getLdAddr(), outstandingLdAddr));

  BanbaSugar::comment("---- Finished updating outstanding_ld_addr ----");

  BanbaSugar::comment("---- Assigning outputs ----");

  driveRdReqValid(rdReqValid);
  driveRdReqId(getPortIdxToLoad());
  driveLdIssueTransfer(ldIssueTransfer);
  driveLdOutstanding(ldOutstanding);
  driveOutstandingLdAddr(outstandingLdAddr);
}
