# Generate the C++ code of the dialect and of its attribute
set(LLVM_TARGET_DEFINITIONS BanbaConfig.td)
mlir_tablegen(BanbaConfigDialect.h.inc -gen-dialect-decls -dialect=banba_config)
mlir_tablegen(BanbaConfigDialect.cpp.inc -gen-dialect-defs -dialect=banba_config)
mlir_tablegen(BanbaConfigAttrs.h.inc -gen-attrdef-decls
              -attrdefs-dialect=banba_config)
mlir_tablegen(BanbaConfigAttrs.cpp.inc -gen-attrdef-defs
              -attrdefs-dialect=banba_config)
add_public_tablegen_target(BanbaConfigIncGen)

# Dynamatic registers the banba_config dialect
add_dependencies(dynamatic-headers BanbaConfigIncGen)

# The library of the config dialect, linked by lsq-generator-banba
# and by any HLS tool that uses Banba
add_mlir_library(BanbaConfig
  BanbaConfig.cpp

  DEPENDS
  BanbaConfigIncGen

  LINK_LIBS PUBLIC
  MLIRIR
)

target_include_directories(BanbaConfig PUBLIC
  ${CMAKE_CURRENT_SOURCE_DIR}
  # The generated files are written to the build folder
  ${CMAKE_CURRENT_BINARY_DIR}
)
