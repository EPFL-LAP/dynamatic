# The library of the banba dialect, linked by lsq-generator-banba
add_mlir_library(BanbaDialect
  BanbaAttributes.cpp
  BanbaDialect.cpp
  BanbaDrivers.cpp
  ConstructLsq.cpp
  LowerToHw.cpp

  DEPENDS
  BanbaIncGen

  LINK_LIBS PUBLIC
  BanbaConfig
  CIRCTHW
  MLIRIR
)

target_include_directories(BanbaDialect PUBLIC
  ${CMAKE_CURRENT_SOURCE_DIR}/../include
  # The generated files are written to the build folder
  ${CMAKE_CURRENT_BINARY_DIR}/../include
)
