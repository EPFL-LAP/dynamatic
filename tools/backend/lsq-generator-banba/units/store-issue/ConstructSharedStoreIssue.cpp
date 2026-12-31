#include "BanbaDialect.h"
#include "BanbaSugar.h"

using namespace banba;

void shared::StoreIssueOp::constructRegion() {
  BanbaSugarScope scope(getOperation());

  setModComment(getOperation(), ModComment);
  setSvFileSuffix(getOperation(), "store_issue");

  BanbaSugar::comment("---- Deciding whether a store can be issued ----");

  BanbaValue stAddr = getStAddr();
  BanbaValue ldOutstanding = getLdOutstanding();
  BanbaValue outstandingLdAddr = getOutstandingLdAddr();

  BanbaSugar::comment({"We cannot store to an address",
                       "to which there is an outstanding load."});
  BanbaValue outstandingLdHasSameAddr =
      BanbaSugar::createNamedWire(ldOutstanding & (stAddr == outstandingLdAddr),
                                  "outstanding_ld_has_same_addr");

  BanbaValue stIsAllocated = getStIsAllocated();
  BanbaValue stAddrValid = getStAddrValid();
  BanbaValue noOlderLd = getNoOlderLd();
  BanbaValue noStoreToIssue = getNoStoreToIssue();

  BanbaSugar::comment(
      {"The base conditions are the conditions that are used",
       "to compute both data_to_store_ready and wr_req_valid:",
       "- the store entry is allocated,",
       "- the address of the store is valid,",
       "- no allocated load is older than the store,",
       "- the outstanding load does not have the address of the store,",
       "- the store entry has not already been issued."});
  BanbaValue baseConds = BanbaSugar::createNamedWire(
      stIsAllocated & stAddrValid & noOlderLd & ~outstandingLdHasSameAddr &
          ~noStoreToIssue,
      "base_conds");

  BanbaValue wrReqReady = getWrReqReady();

  BanbaSugar::comment({"data_to_store_ready is 1",
                       "when the base conditions hold,",
                       "and wr_req_ready is 1."});
  BanbaValue dataToStoreReady = BanbaSugar::createNamedWire(
      baseConds & wrReqReady, "data_to_store_ready");

  BanbaValue dataToStoreValid = getDataToStoreValid();

  BanbaSugar::comment({"wr_req_valid is 1", "when the base conditions hold,",
                       "and data_to_store_valid is 1."});
  BanbaValue wrReqValid =
      BanbaSugar::createNamedWire(baseConds & dataToStoreValid, "wr_req_valid");

  BanbaSugar::comment(
      "---- Finished deciding whether a store can be issued ----");

  BanbaSugar::comment({"st_issue_transfer is 1", "when wr_req_valid is 1,",
                       "and wr_req_ready is 1."});
  BanbaValue stIssueTransfer =
      BanbaSugar::createNamedWire(wrReqValid & wrReqReady, "st_issue_transfer");

  BanbaSugar::comment("---- Assigning outputs ----");

  driveWrReqValid(wrReqValid);
  driveDataToStoreReady(dataToStoreReady);
  driveStIssueTransfer(stIssueTransfer);
}
