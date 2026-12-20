#include "BanbaDialect.h"
#include "BanbaSugar.h"

using namespace banba;

void shared::GroupAllocatorOp::constructRegion() {
  BanbaSugarScope scope(getOperation());
}
