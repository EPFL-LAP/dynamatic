# Generates the Vivado floating-point IP cores (target vivado-ip-cores). The
# target only exists if Vivado is found.
#
# Vivado runs in the directory vivado-ip of the build directory, so all the
# files that it writes stay there:
#
#   build/vivado-ip/
#   ├── vivado_ip_cores.v   Simulation wrappers of all IP cores
#   ├── vivado.log          Log of the last Vivado run
#   ├── .gen/               Files that Vivado generates for each IP core
#   ├── .srcs/              Configuration of each IP core
#   └── .Xil/               Temporary files of Vivado

# Vivado's settings script defines XILINX_VIVADO.
find_program(VIVADO_EXECUTABLE vivado HINTS ENV XILINX_VIVADO PATH_SUFFIXES bin)

if(NOT VIVADO_EXECUTABLE)
  message(STATUS
    "vivado not found: the Vivado floating-point IP cores are not generated "
    "(set VIVADO_EXECUTABLE to the vivado executable to generate them)")
  return()
endif()
message(STATUS "Found vivado: ${VIVADO_EXECUTABLE}")

# The tcl scripts that create the IP cores, one per IP core; the synthesis
# script (synthesize.sh) sources the same scripts.
set(VIVADO_IP_SCRIPT_DIR ${DYNAMATIC_SOURCE_DIR}/tools/backend/synth-resources)
set(VIVADO_IP_SCRIPTS
  ${VIVADO_IP_SCRIPT_DIR}/addf_vitis_hls_single_precision_lat_8.tcl
  ${VIVADO_IP_SCRIPT_DIR}/cmpf_vitis_hls_single_precision_lat_0.tcl
  ${VIVADO_IP_SCRIPT_DIR}/divf_vitis_hls_single_precision_lat_28.tcl
  ${VIVADO_IP_SCRIPT_DIR}/mulf_vitis_hls_single_precision_lat_4.tcl
  ${VIVADO_IP_SCRIPT_DIR}/subf_vitis_hls_single_precision_lat_8.tcl
)

set(VIVADO_IP_DIR ${DYNAMATIC_BINARY_DIR}/vivado-ip)
file(MAKE_DIRECTORY ${VIVADO_IP_DIR})

add_custom_command(
  OUTPUT ${VIVADO_IP_DIR}/vivado_ip_cores.v
  COMMAND ${VIVADO_EXECUTABLE} -mode batch -nojournal -log vivado.log
          -source ${CMAKE_CURRENT_SOURCE_DIR}/generate-ip-cores.tcl
          -tclargs ${VIVADO_IP_SCRIPTS}
  WORKING_DIRECTORY ${VIVADO_IP_DIR}
  DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/generate-ip-cores.tcl
          ${VIVADO_IP_SCRIPTS}
  COMMENT "Generating the Vivado floating-point IP cores"
  VERBATIM
)
add_custom_target(vivado-ip-cores ALL
  DEPENDS ${VIVADO_IP_DIR}/vivado_ip_cores.v)
