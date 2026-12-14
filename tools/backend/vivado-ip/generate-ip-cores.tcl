# Generates Vivado floating-point IP cores and concatenates their Verilog
# simulation wrappers into the file vivado_ip_cores.v of the working directory.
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
}

# Write the file only once all IP cores are generated, so that a failed run
# leaves no incomplete file behind.
set output [open vivado_ip_cores.v w]
puts -nonewline $output $wrappers
close $output
