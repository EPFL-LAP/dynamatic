# Generate the C++ code of the dialect and of its operations
set(LLVM_TARGET_DEFINITIONS Banba.td)
mlir_tablegen(BanbaDialect.h.inc -gen-dialect-decls -dialect=banba)
mlir_tablegen(BanbaDialect.cpp.inc -gen-dialect-defs -dialect=banba)
mlir_tablegen(Banba.h.inc -gen-op-decls)
mlir_tablegen(Banba.cpp.inc -gen-op-defs)

# Generate the C++ code of the interfaces
set(LLVM_TARGET_DEFINITIONS BanbaInterfaces.td)
mlir_tablegen(BanbaInterfaces.h.inc -gen-op-interface-decls)
mlir_tablegen(BanbaInterfaces.cpp.inc -gen-op-interface-defs)

# Generate the port names of the operations, with banba-tblgen
set(LLVM_TARGET_DEFINITIONS Banba.td)
tablegen(BANBA BanbaPortNames.cpp.inc -gen-banba-port-names)

# Generate the named drivers of the operations, with banba-tblgen
tablegen(BANBA BanbaNamedDrivers.h.inc -gen-banba-named-drivers)

add_public_tablegen_target(BanbaIncGen)
