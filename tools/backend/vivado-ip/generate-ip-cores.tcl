# Generates Vivado floating-point IP cores and concatenates their Verilog
# simulation wrappers into the file vivado_ip_cores.v of the working directory.
# Also writes the ModelSim script compile-sim-lib.do to the working directory;
# run from there, it compiles the simulation libraries that the wrappers
# instantiate into the directory modelsim-lib, and maps the libraries in the
# ModelSim configuration file (modelsim.ini) of the working directory.
#
# Arguments: the tcl scripts that create the IP cores, one per IP core; each
# script is named after the IP core that it creates.

set ipScripts $argv

# The part must be the one that the synthesis script (synthesize.sh) targets.
create_project -in_memory -part xc7k160tfbg484-2

# Version of the floating-point IP, which the IP scripts read.
set fpo_ver 7.1

# Verilog code of the simulation wrappers of all IP cores.
set wrappers ""
# Names of all IP cores.
set ipNames {}
# Source files of the simulation libraries of all IP cores in compilation
# order, as pairs of a library and a file.
set simLibFiles {}
# Names of the files in `simLibFiles`: every IP core has its own copy of the
# files of the libraries, of which only the first one is compiled.
set simLibFileNames {}
foreach ipScript $ipScripts {
  source $ipScript
  set ipName [file rootname [file tail $ipScript]]
  lappend ipNames $ipName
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
      lappend simLibFiles [list [get_property LIBRARY $simFile] $simFile]
    }
  }
}

# The ModelSim configuration file holds the paths of the libraries, and the
# simulation of a circuit uses a copy of it, so the paths are absolute.
set outputFile [pwd]/vivado_ip_cores.v
set simLibDir [pwd]/modelsim-lib

# VHDL sources of the Xilinx primitives.
set primitiveDir $::env(XILINX_VIVADO)/data/vhdl/src/unisims
# The primitives that the IP cores instantiate. The sources of the IP cores
# are encrypted, so the list was determined by removing primitives until the
# simulator no longer bound all components of the IP cores; the ModelSim
# script checks that the list is complete.
set primitives {
  primitive/DSP48E1.vhd
  primitive/FDRE.vhd
  primitive/LUT1.vhd
  primitive/LUT5.vhd
  primitive/LUT6.vhd
  primitive/MUXCY.vhd
  primitive/XORCY.vhd
  retarget/FDE.vhd
}
# Verilog file with the global set/reset signals, which the primitives refer to.
set globalSignalsFile $::env(XILINX_VIVADO)/data/verilog/src/glbl.v

# ModelSim commands that compile the simulation libraries.
set simLibScript "onerror {quit -f -code 1}\n"
# Libraries for which `simLibScript` already has the commands that create them.
set createdSimLibs {}
# Libraries with Verilog modules. ModelSim only finds the Verilog modules of
# the libraries that it is told to search, unlike VHDL entities, which name
# their library.
set verilogSimLibs {}
# Adds the commands that compile `files` into `library` to `simLibScript`.
proc compileSimLib {library files} {
  global simLibScript createdSimLibs verilogSimLibs simLibDir
  if {[lsearch -exact $createdSimLibs $library] < 0} {
    lappend createdSimLibs $library
    append simLibScript "vlib $simLibDir/$library\n"
    append simLibScript "vmap $library $simLibDir/$library\n"
  }
  foreach file $files {
    if {[string match *.vhd $file]} {
      append simLibScript "vcom -quiet -93 -work $library $file\n"
    } else {
      append simLibScript "vlog -quiet -work $library $file\n"
      if {[lsearch -exact $verilogSimLibs $library] < 0} {
        lappend verilogSimLibs $library
      }
    }
  }
}

# The VHDL primitives, after the packages that declare them.
compileSimLib unisim [list $primitiveDir/unisim_VPKG.vhd $primitiveDir/unisim_retarget_VCOMP.vhd]
foreach primitive $primitives {
  compileSimLib unisim [list $primitiveDir/$primitive]
}
# The libraries of the IP cores name the library of the Verilog primitives, so
# it must exist, but they instantiate none of its primitives.
compileSimLib unisims_ver {}
foreach simLibFile $simLibFiles {
  compileSimLib [lindex $simLibFile 0] [list [lindex $simLibFile 1]]
}
# The simulator searches these libraries for the Verilog modules that the
# wrappers instantiate and for the primitives.
set searchedSimLibs [concat $verilogSimLibs unisim]

# Check that the libraries are complete: load all IP cores, compiled to a
# library of their own that is deleted after the check. The simulator only
# warns when it finds no entity for a component (message 3473), which makes
# the IP cores compute wrong results; the check turns the warning into an
# error.
append simLibScript "vlib $simLibDir/check\n"
append simLibScript "vlog -quiet -work $simLibDir/check $outputFile $globalSignalsFile\n"
append simLibScript "vsim -error 3473 -lib $simLibDir/check"
foreach searchedSimLib $searchedSimLibs {
  append simLibScript " -L $searchedSimLib"
}
append simLibScript " $ipNames glbl\n"
append simLibScript "quit -sim\n"
append simLibScript "file delete -force $simLibDir/check\n"

# Make the simulator search `searchedSimLibs`: the setting goes right after
# the header of the simulator's section of the configuration file.
append simLibScript "set configFile \[open modelsim.ini r\]\n"
append simLibScript "quietly set config \[read \$configFile\]\n"
append simLibScript "close \$configFile\n"
append simLibScript "regsub {\\n\\\[vsim\\\]\\n} \$config {&LibrarySearchPath = $searchedSimLibs\n} config\n"
append simLibScript "set configFile \[open modelsim.ini w\]\n"
append simLibScript "puts -nonewline \$configFile \$config\n"
append simLibScript "close \$configFile\n"
append simLibScript "quit -f\n"

# Write the files only once all IP cores are generated, so that a failed run
# leaves no incomplete file behind.
set output [open $outputFile w]
puts -nonewline $output $wrappers
close $output
set output [open compile-sim-lib.do w]
puts -nonewline $output $simLibScript
close $output
