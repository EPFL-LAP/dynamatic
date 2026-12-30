#include "BanbaDialect.h"
#include "BanbaSugar.h"

using namespace banba;

void MemoryControlFsmOp::constructRegion() {
  BanbaSugarScope scope(getOperation());

  setModComment(getOperation(), ModComment);
  setOutputFile(getOperation(), "memory_control_fsm");

  BanbaSugar::comment("---- Declaring the registers ----");

  BanbaReg memStartReadyReg =
      BanbaSugar::createReg(getClk(),           // clk
                            getRst(),           // rst
                            BanbaValue(1, 1),   // resetValue
                            "mem_start_ready"); // name

  BanbaReg ctrlEndReadyReg =
      BanbaSugar::createReg(getClk(),          // clk
                            getRst(),          // rst
                            BanbaValue(0, 1),  // resetValue
                            "ctrl_end_ready"); // name

  BanbaReg memEndValidReg =
      BanbaSugar::createReg(getClk(),         // clk
                            getRst(),         // rst
                            BanbaValue(0, 1), // resetValue
                            "mem_end_valid"); // name

  BanbaValue memStartReady = memStartReadyReg.getValue();
  BanbaValue ctrlEndReady = ctrlEndReadyReg.getValue();
  BanbaValue memEndValid = memEndValidReg.getValue();

  BanbaSugar::comment("---- Finished declaring the registers ----");

  BanbaSugar::comment("---- Updating mem_end_valid ----");

  BanbaValue groupInitValid = getGroupInitValid();
  BanbaValue ctrlEndValid = getCtrlEndValid();
  BanbaValue lsqEmpty = getLsqEmpty();

  OrReduceOp orReduce = BanbaSugar::createOp<OrReduceOp>(groupInitValid);

  BanbaSugar::comment({"The memory operations of the function have ended when:",
                       "1) ctrl_end_valid is 1,", "2) the LSQ is empty,",
                       "3) no group is allocating in this cycle."});
  BanbaValue memEndValidEn = BanbaSugar::createNamedWire(
      ctrlEndValid & lsqEmpty & ~orReduce.getReduced(), "mem_end_valid_en");

  BanbaSugar::comment({"mem_end_valid becomes 1 when mem_end_valid_en is 1,",
                       "and then stays 1."});
  memEndValidReg.driveNext(memEndValid | memEndValidEn);

  BanbaSugar::comment("---- Finished updating mem_end_valid ----");

  BanbaSugar::comment("---- Updating ctrl_end_ready ----");

  BanbaSugar::comment({"ctrl_end_ready becomes 1", "when ctrl_end_ready is 0,",
                       "and mem_end_valid_en is 1."});
  BanbaValue ctrlEndReadyBecomesOne = BanbaSugar::createNamedWire(
      ~ctrlEndReady & memEndValidEn, "ctrl_end_ready_becomes_one");

  BanbaSugar::comment({"ctrl_end_ready stays 1", "when ctrl_end_ready is 1,",
                       "and ctrl_end_valid is 0."});
  BanbaValue ctrlEndReadyStaysOne = BanbaSugar::createNamedWire(
      ctrlEndReady & ~ctrlEndValid, "ctrl_end_ready_stays_one");

  ctrlEndReadyReg.driveNext(ctrlEndReadyBecomesOne | ctrlEndReadyStaysOne);

  BanbaSugar::comment("---- Finished updating ctrl_end_ready ----");

  BanbaSugar::comment("---- Updating mem_start_ready ----");

  BanbaValue memStartValid = getMemStartValid();
  BanbaValue memEndReady = getMemEndReady();

  BanbaSugar::comment({"mem_end_transfer is 1", "when mem_end_valid is 1,",
                       "and mem_end_ready is 1."});
  BanbaValue memEndTransfer = BanbaSugar::createNamedWire(
      memEndValid & memEndReady, "mem_end_transfer");

  BanbaSugar::comment({"mem_start_ready stays 1", "when mem_start_ready is 1,",
                       "and mem_start_valid is 0."});
  BanbaValue memStartReadyStaysOne = BanbaSugar::createNamedWire(
      memStartReady & ~memStartValid, "mem_start_ready_stays_one");

  BanbaSugar::comment("mem_start_ready becomes 1 when mem_end_transfer is 1.");
  memStartReadyReg.driveNext(memStartReadyStaysOne | memEndTransfer);

  BanbaSugar::comment("---- Finished updating mem_start_ready ----");

  BanbaSugar::comment("---- Assigning outputs ----");

  driveMemStartReady(memStartReady);
  driveCtrlEndReady(ctrlEndReady);
  driveMemEndValid(memEndValid);
}
