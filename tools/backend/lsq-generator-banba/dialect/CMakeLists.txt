# Generate the C++ code of the dialect and of its operations
set(LLVM_TARGET_DEFINITIONS Banba.td)
mlir_tablegen(BanbaDialect.h.inc -gen-dialect-decls -dialect=banba)
mlir_tablegen(BanbaDialect.cpp.inc -gen-dialect-defs -dialect=banba)
mlir_tablegen(Banba.h.inc -gen-op-decls)
mlir_tablegen(Banba.cpp.inc -gen-op-defs)
add_public_tablegen_target(BanbaIncGen)

# The library of the banba dialect, linked by lsq-generator-banba
add_mlir_library(BanbaDialect
  BanbaDialect.cpp

  DEPENDS
  BanbaIncGen

  LINK_LIBS PUBLIC
  BanbaConfig
  MLIRIR
)

target_include_directories(BanbaDialect PUBLIC
  ${CMAKE_CURRENT_SOURCE_DIR}
  # The generated files are written to the build folder
  ${CMAKE_CURRENT_BINARY_DIR}
)
