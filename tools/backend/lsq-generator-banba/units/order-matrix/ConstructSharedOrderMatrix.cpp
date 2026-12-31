#include "BanbaDialect.h"
#include "BanbaSugar.h"

using namespace banba;

void shared::OrderMatrixOp::constructRegion() {
  BanbaSugarScope scope(getOperation());

  setModComment(getOperation(), ModComment);
  setSvFileSuffix(getOperation(), "order_matrix");

  ArchConfigAttr archConfig = BanbaSugarScope::getArchConfig();

  unsigned ldQDepth = archConfig.getLdQDepth();
  unsigned stQDepth = archConfig.getStQDepth();

  BanbaValue ldQAllocating = getLdQAllocating();
  BanbaValue storeIsOlderGa = getStoreIsOlderGa();
  BanbaValue stQIsAllocated = getStQIsAllocated();
  BanbaValue stQDeallocating = getStQDeallocating();

  BanbaSugar::comment(
      {"Each load entry has a row, updated in three steps.", "- row_updated:",
       "  A store entry is older than an allocating load entry",
       "  if the store entry is already allocated,",
       "  OR if the group allocator says so",
       "  (which happens when a load and a store are in the same",
       "  basic block, and the store is first in program order)",
       "- row_selected:", "  Select to use the 'updated' row",
       "  only if a load entry is allocating", "- store_is_older_next:",
       "  Finally, mark deallocating store entries as younger,",
       "  for all loads (not just allocating ones)"});

  SmallVector<Value> rows;
  for (unsigned i = 0; i < ldQDepth; ++i) {
    BanbaReg rowReg =
        BanbaSugar::createReg(getClk(),                // clk
                              getRst(),                // rst
                              BanbaValue(0, stQDepth), // resetValue
                              "store_is_older_" + std::to_string(i)); // name

    BanbaValue row = rowReg.getValue();

    BanbaValue rowUpdated = BanbaSugar::createNamedWire(
        stQIsAllocated | storeIsOlderGa[i], "row_updated_" + std::to_string(i));

    BanbaValue rowSelected = BanbaSugar::createNamedWire(
        BanbaSugar::select(ldQAllocating[i], rowUpdated, row),
        "row_selected_" + std::to_string(i));

    rowReg.driveNext(~stQDeallocating & rowSelected);

    rows.push_back(row);
  }

  driveStoreIsOlder(BanbaSugar::concatToArray(rows));
}
