# Banba's own tablegen tool, which generates code that mlir-tblgen does not
add_subdirectory(banba-tblgen)

# Generates the C++ code of the banba dialect
add_subdirectory(dialect)

# LLVM's CMake checks that a library lists each .cpp file of this folder.
# lsq-generator-banba.cpp belongs to the tool, not to the library.
set(LLVM_OPTIONAL_SOURCES lsq-generator-banba.cpp)

# The library of the banba dialect, linked by lsq-generator-banba
add_mlir_library(BanbaDialect
  dialect/BanbaDialect.cpp
  units/caller-param/ConstructCallerParamOps.cpp
  units/lsq/ConstructLsq.cpp
  units/group-allocator/ConstructSharedGroupAllocator.cpp
  units/load-queue/ConstructSharedLoadQueue.cpp
  units/store-queue/ConstructSharedStoreQueue.cpp
  units/order-matrix/ConstructSharedOrderMatrix.cpp
  units/port-to-queue-dispatcher/ConstructPortToQueueDispatcher.cpp
  units/dependency-check/ConstructSharedDependencyCheck.cpp
  units/write-response/ConstructSharedWriteResponse.cpp
  units/load-issue/ConstructSharedLoadIssue.cpp
  units/load-return/ConstructSharedLoadReturn.cpp
  units/get-load-info/ConstructSharedGetLoadInfo.cpp
  units/load-addr-ready/ConstructSharedLoadAddrReady.cpp
  units/get-store-info/ConstructSharedGetStoreInfo.cpp
  units/older-load-check/ConstructSharedOlderLoadCheck.cpp
  units/store-issue/ConstructSharedStoreIssue.cpp
  units/store-data-ready/ConstructSharedStoreDataReady.cpp
  units/memory-control-fsm/ConstructMemoryControlFsm.cpp
  units/memory-handshake/ConstructMemoryHandshake.cpp
  generation-steps/LowerToHw.cpp
  generation-steps/CreateTopModule.cpp

  DEPENDS
  BanbaIncGen

  LINK_LIBS PUBLIC
  BanbaConfig
  CIRCTHW
  MLIRIR
)

target_include_directories(BanbaDialect PUBLIC
  ${CIRCT_INCLUDE_DIRS}
  ${CMAKE_CURRENT_SOURCE_DIR}/dialect
  ${CMAKE_CURRENT_SOURCE_DIR}/generation-steps
  # The generated files are written to the build folder
  ${CMAKE_CURRENT_BINARY_DIR}/dialect
)

set(LLVM_LINK_COMPONENTS
  Support
)

add_llvm_tool(lsq-generator-banba
  lsq-generator-banba.cpp
)

llvm_update_compile_flags(lsq-generator-banba)
target_include_directories(lsq-generator-banba PRIVATE ${CIRCT_INCLUDE_DIRS})
target_link_libraries(lsq-generator-banba
  PRIVATE
  CIRCTExportVerilog
  CIRCTHW
  CIRCTSV
  CIRCTSeq
  CIRCTSeqToSV
  BanbaConfig
  BanbaDialect

  MLIRAsmParser
  MLIRIR
  MLIRPass
  MLIRSupport
  )
