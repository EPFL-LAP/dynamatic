#include "BanbaDialect.h"
#include "BanbaSugar.h"

using namespace banba;

void shared::DependencyCheckOp::constructRegion() {
  BanbaSugarScope scope(getOperation());

  setModComment(getOperation(), ModComment);
  setSvFileSuffix(getOperation(), "dependency_check");

  unsigned stQDepth = BanbaSugarScope::getArchConfig().getStQDepth();

  BanbaValue ldQHead = getLdQHead();
  BanbaValue ldAddr = getLdAddr();

  BanbaSugar::comment({"The row of the order matrix",
                       "for the entry at the head of the load queue:",
                       "one bit for each store entry,",
                       "1 when the store is older than the load."});

  BanbaValue storeIsOlder = getStoreIsOlder();

  BanbaValue storeIsOlderThanLd = BanbaSugar::createNamedWire(
      storeIsOlder[ldQHead], "store_is_older_than_ld");

  BanbaSugar::comment({"One bit for each store entry,",
                       "1 when the address of the store entry",
                       "is equal to the address of the load."});

  BanbaValue stQAddr = getStQAddr();

  SmallVector<Value> addrSameBits;
  for (unsigned i = 0; i < stQDepth; ++i)
    addrSameBits.push_back(stQAddr[i] == ldAddr);

  BanbaValue addrSame = BanbaSugar::createNamedWire(
      BanbaSugar::concatToInt(addrSameBits), "addr_same");

  BanbaValue stQIsAllocated = getStQIsAllocated();
  BanbaValue stQAddrValid = getStQAddrValid();

  BanbaSugar::comment(
      {"One bit for each store entry,",
       "1 when the store conflicts with the load:",
       "- the store entry is allocated,", "- the store is older than the load,",
       "- the address of the store is equal to the address of the load,",
       "  or the address of the store is not valid yet."});

  BanbaValue ldStConflict = BanbaSugar::createNamedWire(
      stQIsAllocated & storeIsOlderThanLd & (addrSame | ~stQAddrValid),
      "ld_st_conflict");

  BanbaSugar::comment(
      {"A read-after-write (RAW) violation is a load that reads the memory",
       "before an older store to the same address has written to it.",
       "We have proven that the load causes no RAW violations",
       "when no store conflicts with the load."});

  OrReduceOp orReduce = BanbaSugar::createOp<OrReduceOp>(ldStConflict);

  driveProvenNoRawViols(~orReduce.getReduced());
}
