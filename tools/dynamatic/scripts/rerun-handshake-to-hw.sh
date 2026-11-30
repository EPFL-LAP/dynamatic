#!/bin/bash

source "$1"/tools/dynamatic/scripts/utils.sh

# ============================================================================ #
# Variable definitions
# ============================================================================ #

# Script arguments
DYNAMATIC_DIR=$1
OUTPUT_DIR=$2
INSTRUMENT_II=$3

DYNAMATIC_OPT_BIN="$DYNAMATIC_DIR/bin/dynamatic-opt"

# Generated directories/files
COMP_DIR="$OUTPUT_DIR/comp"

F_HANDSHAKE_EXPORT="$COMP_DIR/handshake_export.mlir"
F_HW="$COMP_DIR/hw.mlir"

# ============================================================================ #
# Handshake to HW flow
# ============================================================================ #

LOWER_TO_HW_PASS="--lower-handshake-to-hw=instrument-ii=${INSTRUMENT_II:-0}"

# handshake level -> hw level
"$DYNAMATIC_OPT_BIN" "$F_HANDSHAKE_EXPORT" $LOWER_TO_HW_PASS \
  > "$F_HW"
exit_on_fail "Failed to lower to HW" "Lowered to HW"

echo_info "Handshake to HW succeeded"
