#include "BanbaDialect.h"
#include "BanbaSugar.h"

using namespace banba;

void shared::DependencyCheckOp::constructRegion() {
  BanbaSugarScope scope(getOperation());

  setModComment(getOperation(), ModComment);
  setOutputFile(getOperation(), "dependency_check");

  unsigned stQDepth = BanbaSugarScope::getArchConfig().getStQDepth();

  BanbaValue ldQIsAllocated = getLdQIsAllocated();
  BanbaValue ldQHead = getLdQHead();
  BanbaValue ldQPortIdx = getLdQPortIdx();
  BanbaValue ldPortAddr = getLdPortAddr();
  BanbaValue ldPortAddrValid = getLdPortAddrValid();

  BanbaSugar::comment(
      {"As we wish to issue the load entry at the head of the load queue,",
       "we need its address.", "The address is not stored in the LSQ,",
       "and must be taken from the load port.",
       "We therefore need to get the load port",
       "from the load entry at the head of the load queue."});

  BanbaValue portIdxToLoad =
      BanbaSugar::createNamedWire(ldQPortIdx[ldQHead], "port_idx_to_load");

  BanbaValue ldAddr =
      BanbaSugar::createNamedWire(ldPortAddr[portIdxToLoad], "ld_addr");

  BanbaValue ldAddrValid = BanbaSugar::createNamedWire(
      ldPortAddrValid[portIdxToLoad], "ld_addr_valid");

  BanbaSugar::comment({"The entry at the head of the load queue can only issue",
                       "when the entry is allocated",
                       "and the address of the entry is valid."});

  BanbaValue ldAllocatedAndAddrValid = BanbaSugar::createNamedWire(
      ldQIsAllocated[ldQHead] & ldAddrValid, "ld_allocated_and_addr_valid");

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

  BanbaSugar::comment("The load can issue when no store conflicts with it.");

  driveLdIssueValid(ldAllocatedAndAddrValid &
                    (ldStConflict == BanbaValue(0, stQDepth)));
}
