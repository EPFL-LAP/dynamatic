#include "BanbaDialect.h"
#include "BanbaSugar.h"

using namespace banba;

void shared::OlderLoadCheckOp::constructRegion() {
  BanbaSugarScope scope(getOperation());

  setModComment(getOperation(), ModComment);

  unsigned ldQDepth = BanbaSugarScope::getArchConfig().getLdQDepth();

  BanbaValue stQIssue = getStQIssue();
  BanbaValue ldQIsAllocated = getLdQIsAllocated();
  BanbaValue storeIsOlder = getStoreIsOlder();

  BanbaSugar::comment({"One bit for each load entry,",
                       "1 when the load entry is allocated,",
                       "and the load is older than the store."});

  SmallVector<Value> olderLdBits;
  for (unsigned i = 0; i < ldQDepth; ++i) {
    BanbaValue storeIsOlderThanThisLd = storeIsOlder[i][stQIssue];

    olderLdBits.push_back(ldQIsAllocated[i] & ~storeIsOlderThanThisLd);
  }

  BanbaValue olderLd = BanbaSugar::createNamedWire(
      BanbaSugar::concatToInt(olderLdBits), "older_ld");

  OrReduceOp orReduce = BanbaSugar::createOp<OrReduceOp>(olderLd);

  driveNoOlderLd(~orReduce.getReduced());
}
