#ifndef BANBA_TD
#define BANBA_TD

include "mlir/IR/OpBase.td"
include "mlir/IR/RegionKindInterface.td"
include "BanbaConfig.td"

def Banba_Dialect : Dialect {
  let name = "banba";
  let cppNamespace = "::banba";

  let summary = "Banba dialect for generating out-of-order spatial LSQs";
}

include "BanbaTypes.td"
include "BanbaTraits.td"
include "BanbaInterfaces.td"
include "CommonOps.td"
include "LsqOp.td"

#endif // BANBA_TD
