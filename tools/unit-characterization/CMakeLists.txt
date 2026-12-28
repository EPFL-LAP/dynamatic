set(LLVM_LINK_COMPONENTS
  Support
)

add_llvm_tool(unit-characterization-gen
  unit-characterization-gen.cpp
)

llvm_update_compile_flags(unit-characterization-gen)
target_link_libraries(unit-characterization-gen
  PRIVATE
  DynamaticHandshake

  MLIRIR
  MLIRSupport
  )
