# Generates Vivado floating-point IP cores and concatenates their Verilog
# simulation wrappers into the file vivado_ip_cores.v of the working directory.
# Also writes the ModelSim script compile-sim-lib.do to the working directory;
# run from there, it compiles the simulation libraries that the wrappers
# instantiate into the directory modelsim-lib, and maps the libraries in the
# ModelSim configuration file (modelsim.ini) of the working directory.
#
# Arguments: the tcl scripts that create the IP cores, one per IP core; each
# script is named after the IP core that it creates.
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
# - Command Reference Manual: the commands vlib, vmap, vcom, vlog, and vsim.
# - User's Manual: the variables of modelsim.ini (e.g., LibrarySearchPath).

set ipScripts $argv

# The part must be the one that the synthesis script (synthesize.sh) targets.
create_project -in_memory -part xc7k160tfbg484-2

# Version of the floating-point IP, which the IP scripts read.
set fpo_ver 7.1

# Source files of the simulation libraries in compilation order: maps each
# library to its files. The libraries of the Xilinx primitives come first, as
# the libraries of the IP cores instantiate them. They are compiled in full:
# the sources of the IP cores are encrypted and do not tell which primitives
# they instantiate.
set simLibFiles [dict create]
# VHDL primitives: the packages that declare them, then the sources of each
# directory in the order of the file that lists them, one per line.
set vhdlPrimitiveDir $::env(XILINX_VIVADO)/data/vhdl/src/unisims
dict lappend simLibFiles unisim $vhdlPrimitiveDir/unisim_VPKG.vhd $vhdlPrimitiveDir/unisim_retarget_VCOMP.vhd
foreach primitiveKind {primitive retarget} {
  set analyzeOrder [open $vhdlPrimitiveDir/$primitiveKind/vhdl_analyze_order r]
  foreach primitive [read $analyzeOrder] {
    dict lappend simLibFiles unisim $vhdlPrimitiveDir/$primitiveKind/$primitive
  }
  close $analyzeOrder
}
# Verilog primitives, which need no compilation order.
dict set simLibFiles unisims_ver [glob $::env(XILINX_VIVADO)/data/verilog/src/unisims/*.v]

# Verilog code of the simulation wrappers of all IP cores.
set wrappers ""
# Names of the files of the IP cores in `simLibFiles`: every IP core has its
# own copy of the files of the libraries, of which only the first one is
# compiled.
set simLibFileNames {}
foreach ipScript $ipScripts {
  source $ipScript
  set ipName [file rootname [file tail $ipScript]]
  # Vivado 2024.2 writes the simulation wrapper in Verilog, whatever the target
  # language of the project is; older versions (e.g., 2019.1) write it in VHDL.
  set wrapperFile [get_files -quiet -all -of_objects [get_ips $ipName] */sim/$ipName.v]
  if {$wrapperFile eq ""} {
    error "no Verilog simulation wrapper for $ipName, this Vivado version is not supported"
  }
  set wrapper [open $wrapperFile r]
  append wrappers [read $wrapper] "\n"
  close $wrapper

  set simFiles [get_files -quiet -all -compile_order sources -used_in simulation -of_objects [get_ips $ipName]]
  foreach simFile $simFiles {
    set simFileName [file tail $simFile]
    # The wrapper is not part of a simulation library.
    if {$simFile ne $wrapperFile && [lsearch -exact $simLibFileNames $simFileName] < 0} {
      lappend simLibFileNames $simFileName
      dict lappend simLibFiles [get_property LIBRARY $simFile] $simFile
    }
  }
}

# ModelSim commands that compile the simulation libraries. The ModelSim
# configuration file holds the paths of the libraries, and the simulation of a
# circuit uses a copy of it, so the paths are absolute.
set simLibScript "onerror {quit -f -code 1}\n"
dict for {library files} $simLibFiles {
  append simLibScript "vlib [pwd]/modelsim-lib/$library\n"
  append simLibScript "vmap $library [pwd]/modelsim-lib/$library\n"
  # One command per language for all files of the library, which is much
  # faster than one command per file.
  set vhdlFiles [lsearch -all -inline $files *.vhd]
  if {$vhdlFiles ne ""} {
    append simLibScript "vcom -quiet -93 -work $library $vhdlFiles\n"
  }
  set verilogFiles [lsearch -all -inline -not $files *.vhd]
  if {$verilogFiles ne ""} {
    append simLibScript "vlog -quiet -work $library $verilogFiles\n"
  }
}
# Make the simulator search the libraries for the Verilog modules that the
# wrappers instantiate: unlike VHDL entities, Verilog modules do not name
# their library. The setting goes right after the header of the simulator's
# section of the configuration file.
append simLibScript "exec sed -i {s/^\\\[vsim\\\]\$/&\\nLibrarySearchPath = [dict keys $simLibFiles]/} modelsim.ini\n"
append simLibScript "quit -f\n"

# Write the files only once all IP cores are generated, so that a failed run
# leaves no incomplete file behind.
set output [open vivado_ip_cores.v w]
puts -nonewline $output $wrappers
close $output
set output [open compile-sim-lib.do w]
puts -nonewline $output $simLibScript
close $output
