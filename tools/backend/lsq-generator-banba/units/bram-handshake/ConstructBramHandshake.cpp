#include "BanbaDialect.h"
#include "BanbaSugar.h"

using namespace banba;

void BramHandshakeOp::constructRegion() {
  BanbaSugarScope scope(getOperation());

  setModComment(getOperation(), ModComment);
  setOutputFile(getOperation(), "bram_handshake");

  driveRdReqReady(BanbaValue(1, 1));
  driveWrReqReady(BanbaValue(1, 1));

  BanbaSugar::comment({"A BRAM answers a request in the next cycle,",
                       "so each response signal is a request signal",
                       "of the previous cycle."});

  BanbaReg rdRespValidReg =
      BanbaSugar::createReg(getClk(),         // clk
                            getRst(),         // rst
                            BanbaValue(0, 1), // resetValue
                            "rd_resp_valid"); // name
  rdRespValidReg.driveNext(getRdReqValid());

  unsigned ldPortIdxWidth =
      BanbaSugarScope::getKernelConfig().getLdPortIdxWidth();

  BanbaReg rdRespIdReg =
      BanbaSugar::createReg(getClk(),                      // clk
                            getRst(),                      // rst
                            BanbaValue(0, ldPortIdxWidth), // resetValue
                            "rd_resp_id");                 // name
  rdRespIdReg.driveNext(getRdReqId());

  BanbaReg wrRespValidReg =
      BanbaSugar::createReg(getClk(),         // clk
                            getRst(),         // rst
                            BanbaValue(0, 1), // resetValue
                            "wr_resp_valid"); // name
  wrRespValidReg.driveNext(getWrReqValid());

  driveRdRespValid(rdRespValidReg.getValue());
  driveRdRespId(rdRespIdReg.getValue());
  driveWrRespValid(wrRespValidReg.getValue());
}
