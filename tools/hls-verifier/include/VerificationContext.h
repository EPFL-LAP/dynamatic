//===- VerificationContext.h ------------------------------------*- C++ -*-===//
//
// Dynamatic is under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef HLS_VERIFIER_VERIFICATION_CONTEXT_H
#define HLS_VERIFIER_VERIFICATION_CONTEXT_H

#include "Utilities.h"
#include "dynamatic/Dialect/Handshake/HandshakeDialect.h"
#include "dynamatic/Dialect/Handshake/HandshakeOps.h"
#include "mlir/Support/IndentedOstream.h"
#include <filesystem>
#include <map>
#include <string>
#include <vector>

using namespace dynamatic;

static const std::string MODELSIM_DIR = "MGC_MSIM";
static const std::string HDL_SRC_DIR = "HDL_SRC";
static const std::string HDL_OUT_DIR = "HDL_OUT";
static const std::string INPUT_VECTORS_DIR = "INPUT_VECTORS";
static const std::string C_SOURCE_DIR = "C_SRC";
static const std::string C_OUT_DIR = "C_OUT";
static const std::string VSIM_SCRIPT_FILE = "simulation_vsim.do";
static const std::string GHDL_SCRIPT_FILE = "simulation_ghdl.sh";
static const std::string XSIM_SCRIPT_FILE = "simulation_xsim.prj";
static const std::string VERILATOR_SCRIPT_FILE = "simulation_verilator.sh";
static const std::string HLS_VERIFY_DIR = "HLS_VERIFY";

enum HdlType { VHDL, VERILOG };

struct VerificationContext {
  VerificationContext(const std::string &simPath,
                      const std::string &cFuvFunctionName,
                      handshake::FuncOp *funcOp, bool vivadoFPU,
                      const std::string &vivadoSimLibDir, HdlType hdl,
                      std::size_t timeout)
      : simPath(simPath), funcOp(funcOp), kernelName(cFuvFunctionName),
        vivadoFPU(vivadoFPU), vivadoSimLibDir(vivadoSimLibDir),
        simLanguage(hdl), timeout(timeout) {}

  static const char SEP = std::filesystem::path::preferred_separator;

  // Path to the simulation directory
  std::string simPath;

  // Pointer to the funcOp of the top-level handshake function
  handshake::FuncOp *funcOp;

  // The name of the top-level handshake function
  std::string kernelName;

  // Whether to use Vivado FPU for floating-point operations
  bool vivadoFPU;

  // Directory of the simulation libraries of the Vivado IP cores, one
  // subdirectory per library; only used with the Vivado FPU
  std::string vivadoSimLibDir;

  // Wheter to use VHDL or VERILOG for the testbench
  HdlType simLanguage;

  // Timeout in number of cycles or 0 if there is none.
  std::size_t timeout;

  bool useVivadoFPU() const { return vivadoFPU; }

  std::string getVhdlTestbenchPath() const {
    return getHdlSrcDir() + SEP + "tb_" + kernelName + ".vhd";
  }

  std::string getVerilogTestbenchPath() const {
    return getHdlSrcDir() + SEP + "tb_" + kernelName + ".v";
  }

  std::string getModelsimDoFilePath() const { return VSIM_SCRIPT_FILE; }
  std::string getGhdlShFilePath() const { return GHDL_SCRIPT_FILE; }
  std::string getXsimPrjFilePath() const { return XSIM_SCRIPT_FILE; }
  std::string getVerilatorShFilePath() const { return VERILATOR_SCRIPT_FILE; }

  std::string getCOutDir() const { return simPath + SEP + C_OUT_DIR; }

  std::string getInputVectorDir() const {
    return simPath + "/" + INPUT_VECTORS_DIR;
  }

  std::string getHdlOutDir() const { return simPath + "/" + HDL_OUT_DIR; }

  std::string getHlsVerifyDir() const { return simPath + "/" + HLS_VERIFY_DIR; }

  std::string getHdlSrcDir() const { return simPath + "/" + HDL_SRC_DIR; }
};

#endif // HLS_VERIFIER_VERIFICATION_CONTEXT_H
