# Generates the Vivado floating-point IP cores (target vivado-ip-cores) and
# compiles their simulation libraries with ModelSim (target
# vivado-ip-sim-lib). Each target only exists if its tool is found.
#
# Vivado and ModelSim run in the directory vivado-ip of the build directory,
# so all the files that they write stay there:
#
#   build/vivado-ip/
#   ├── vivado_ip_cores.v     Simulation wrappers of all IP cores
#   ├── vivado.log            Log of the last Vivado run
#   ├── compile-sim-lib.do    ModelSim script that compiles the libraries
#   ├── modelsim.ini          ModelSim configuration that maps the libraries
#   ├── modelsim.log          Log of the last ModelSim run
#   ├── modelsim-lib/         Simulation libraries, one directory per library
#   ├── .gen/                 Files that Vivado generates for each IP core
#   ├── .srcs/                Configuration of each IP core
#   └── .Xil/                 Temporary files of Vivado

# Vivado's settings script defines XILINX_VIVADO.
find_program(VIVADO_EXECUTABLE vivado HINTS ENV XILINX_VIVADO PATH_SUFFIXES bin)
find_program(VSIM_EXECUTABLE vsim)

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
         ${VIVADO_IP_DIR}/compile-sim-lib.do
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

if(NOT VSIM_EXECUTABLE)
  message(STATUS
    "vsim not found: the simulation libraries of the Vivado IP cores are not "
    "compiled (set VSIM_EXECUTABLE to the vsim executable of ModelSim to "
    "compile them)")
  return()
endif()
message(STATUS "Found vsim: ${VSIM_EXECUTABLE}")

# Configuration file with the settings that the simulation of Dynamatic's
# circuits needs (e.g., the VHDL version).
set(HLS_VERIFIER_MODELSIM_INI
  ${DYNAMATIC_SOURCE_DIR}/tools/hls-verifier/resources/modelsim.ini)

# ModelSim maps the libraries in the configuration file of its working
# directory, which starts as a copy of `HLS_VERIFIER_MODELSIM_INI`. The
# libraries of an earlier run are removed first, so that no stale library
# remains.
add_custom_command(
  OUTPUT ${VIVADO_IP_DIR}/modelsim.ini
  COMMAND ${CMAKE_COMMAND} -E rm -rf ${VIVADO_IP_DIR}/modelsim-lib
  COMMAND ${CMAKE_COMMAND} -E make_directory ${VIVADO_IP_DIR}/modelsim-lib
  COMMAND ${CMAKE_COMMAND} -E copy ${HLS_VERIFIER_MODELSIM_INI}
          ${VIVADO_IP_DIR}/modelsim.ini
  COMMAND ${VSIM_EXECUTABLE} -c -l modelsim.log -do compile-sim-lib.do
  WORKING_DIRECTORY ${VIVADO_IP_DIR}
  DEPENDS ${VIVADO_IP_DIR}/vivado_ip_cores.v
          ${VIVADO_IP_DIR}/compile-sim-lib.do
          ${HLS_VERIFIER_MODELSIM_INI}
  COMMENT "Compiling the simulation libraries of the Vivado IP cores"
  VERBATIM
)
add_custom_target(vivado-ip-sim-lib ALL
  DEPENDS ${VIVADO_IP_DIR}/modelsim.ini)
add_dependencies(vivado-ip-sim-lib vivado-ip-cores)
