# Generates the Vivado floating-point IP cores and compiles what their
# simulation needs into ModelSim libraries; generate-ip-cores.sh runs it in
# Vivado. It writes to the working directory:
#
#   modelsim-lib/         The simulation libraries, one directory per library;
#                         hls-verifier makes the simulator load all of them
#   modelsim.ini          ModelSim configuration file with the location of
#                         each library, which only this script uses, to
#                         compile a library that depends on another one
#   .gen/, .srcs/, .Xil/  Files that Vivado writes for the IP cores
#
# The script has two steps:
#   Step 1: compiles the libraries of the Xilinx primitives
#   Step 2: generates each IP core with Vivado and compiles its files
#
# The commands of ModelSim (vlib, vmap, vcom, and vlog) must be in the path.
#
# Documentation of Vivado:
# - Floating-point IP (PG060):
#   https://docs.amd.com/v/u/en-US/pg060-floating-point
# - Tcl commands that create and generate IP cores (UG896):
#   https://docs.amd.com/r/en-US/ug896-vivado-ip/Using-IP-Tcl-Commands-In-Design-Flows
# - The command get_files (UG835):
#   https://docs.amd.com/r/en-US/ug835-vivado-tcl-commands/get_files
# - Library of the Xilinx primitives, UNISIM (UG900):
#   https://docs.amd.com/r/en-US/ug900-vivado-logic-simulation/UNISIM-Library
# - Simulation libraries for other simulators (UG900):
#   https://docs.amd.com/r/en-US/ug900-vivado-logic-simulation/Compiling-Simulation-Libraries
#
# Documentation of ModelSim, which is not public; the manuals are in the
# directory docs/pdfdocs of the installation:
# - Command Reference Manual: the commands vlib, vmap, vcom, and vlog.

# Directory of this script.
set scriptDir [file dirname [file normalize [info script]]]
# The tcl scripts that create the IP cores, one per IP core; each script is
# named after the IP core that it creates. The synthesis script
# (synthesize.sh) sources the same scripts.
set ipScripts [list \
  $scriptDir/ip-cores/addf_vitis_hls_double_precision_lat_11.tcl \
  $scriptDir/ip-cores/addf_vitis_hls_single_precision_lat_8.tcl \
  $scriptDir/ip-cores/cmpf_vitis_hls_double_precision_lat_0.tcl \
  $scriptDir/ip-cores/cmpf_vitis_hls_single_precision_lat_0.tcl \
  $scriptDir/ip-cores/divf_vitis_hls_double_precision_lat_57.tcl \
  $scriptDir/ip-cores/divf_vitis_hls_single_precision_lat_28.tcl \
  $scriptDir/ip-cores/extf_vitis_hls_single_to_double_precision_lat_0.tcl \
  $scriptDir/ip-cores/mulf_vitis_hls_double_precision_lat_13.tcl \
  $scriptDir/ip-cores/mulf_vitis_hls_single_precision_lat_4.tcl \
  $scriptDir/ip-cores/sitofp_vitis_hls_single_precision_lat_5.tcl \
  $scriptDir/ip-cores/subf_vitis_hls_double_precision_lat_11.tcl \
  $scriptDir/ip-cores/subf_vitis_hls_single_precision_lat_8.tcl \
  $scriptDir/ip-cores/truncf_vitis_hls_double_to_single_precision_lat_0.tcl \
  $scriptDir/ip-cores/uitofp_vitis_hls_single_precision_lat_5.tcl \
]
# Installation directory of Vivado, which Vivado defines.
set vivadoPath $::env(XILINX_VIVADO)

file mkdir modelsim-lib

# Compiles `files`, which are all VHDL or all Verilog, into `library` with
# ModelSim. The first time a library is used, it is created and vmap writes
# its location to modelsim.ini, which the compilation of the libraries that
# depend on it reads.
proc compile {library files} {
  if {![file exists modelsim-lib/$library]} {
    exec vlib modelsim-lib/$library
    exec vmap $library modelsim-lib/$library
  }
  if {[string match *.vhd [lindex $files 0]]} {
    exec vcom -quiet -93 -work $library {*}$files
  } else {
    exec vlog -quiet -work $library {*}$files
  }
}

# ============================================================================ #
# Step 1: compile the libraries of the Xilinx primitives
# ============================================================================ #

# The libraries are compiled in full, as the sources of the IP cores are
# encrypted and do not tell which primitives they instantiate.
# VHDL primitives: the packages that declare them, then the sources of each
# directory in the order of the file that lists them, one per line.
set vhdlPrimitiveDir $vivadoPath/data/vhdl/src/unisims
set vhdlPrimitives [list $vhdlPrimitiveDir/unisim_VPKG.vhd $vhdlPrimitiveDir/unisim_retarget_VCOMP.vhd]
foreach primitiveKind {primitive retarget} {
  set analyzeOrder [open $vhdlPrimitiveDir/$primitiveKind/vhdl_analyze_order r]
  foreach primitive [read $analyzeOrder] {
    lappend vhdlPrimitives $vhdlPrimitiveDir/$primitiveKind/$primitive
  }
  close $analyzeOrder
}
compile unisim $vhdlPrimitives
# Verilog primitives, which need no compilation order.
compile unisims_ver [glob $vivadoPath/data/verilog/src/unisims/*.v]

# ============================================================================ #
# Step 2: generate each IP core with Vivado and compile its files
# ============================================================================ #

# The part must be the one that the synthesis script (synthesize.sh) targets.
create_project -in_memory -part xc7k160tfbg484-2

# Version of the floating-point IP, which the IP scripts read.
set fpo_ver 7.1

foreach ipScript $ipScripts {
  # Create and generate the IP core.
  source $ipScript
  set ipName [file rootname [file tail $ipScript]]

  # The files that the simulation of the IP core needs, in compilation order:
  # those of the libraries that it instantiates, then its simulation wrapper,
  # which is the module that the circuits instantiate. Each file is compiled
  # into the library that Vivado assigns to it. Every IP core has its own copy
  # of the library files, so they are compiled again for each IP core.
  foreach simFile [get_files -quiet -all -compile_order sources -used_in simulation -of_objects [get_ips $ipName]] {
    # Path of the file, in the directory that Vivado writes for the IP core.
    # Example of a library file: `.../hdl/floating_point_v7_1_rfs.vhd`
    # Example of a simulation wrapper:
    # `.../sim/addf_vitis_hls_single_precision_lat_8.v`
    #
    # The library of a library file is named after the IP library and its
    # version; the library of a simulation wrapper is Vivado's default one.
    # Example: Vivado 2024.2 returns `floating_point_v7_1_19` for
    # `floating_point_v7_1_rfs.vhd`
    # Example: Vivado returns `xil_defaultlib` for
    # `addf_vitis_hls_single_precision_lat_8.v`
    set library [get_property LIBRARY $simFile]
    compile $library [list $simFile]
  }
}
