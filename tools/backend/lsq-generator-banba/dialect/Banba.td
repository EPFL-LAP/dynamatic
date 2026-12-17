#ifndef BANBA_TD
#define BANBA_TD

include "mlir/IR/OpBase.td"
include "BanbaConfig.td"

def Banba_Dialect : Dialect {
  let name = "banba";
  let cppNamespace = "::banba";

  let summary = "Banba dialect for generating out-of-order spatial LSQs";
}

def Banba_LsqOp : Op<Banba_Dialect, "lsq"> {
  let summary = "An LSQ";

  let arguments = (ins BanbaConfig_ArchConfigAttr:$arch,
                       BanbaConfig_KernelConfigAttr:$kernel);

  let assemblyFormat = "`arch` `=` $arch `,` `kernel` `=` $kernel attr-dict";
}

#endif // BANBA_TD
