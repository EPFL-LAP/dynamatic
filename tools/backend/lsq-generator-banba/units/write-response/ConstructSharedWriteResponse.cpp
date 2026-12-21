#include "BanbaDialect.h"
#include "BanbaSugar.h"

using namespace banba;

void shared::WriteResponseOp::constructRegion() {
  BanbaSugarScope scope(getOperation());

  setModComment(getOperation(), ModComment);

  unsigned stQDepth = BanbaSugarScope::getArchConfig().getStQDepth();

  BanbaValue wrRespValid = getWrRespValid();
  BanbaValue stQHeadOneHot = getStQHeadOneHot();

  driveStQDeallocating(
      BanbaSugar::select(wrRespValid,               // sel
                         stQHeadOneHot,             // trueValue
                         BanbaValue(0, stQDepth))); // falseValue

  driveWrRespReady(BanbaValue(1, 1));
}
