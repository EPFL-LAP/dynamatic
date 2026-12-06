#include "TranslateLLVMToStd.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlowOps.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/IR/Block.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Location.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/Value.h"
#include "llvm/ADT/PostOrderIterator.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Analysis/ValueTracking.h"
#include "llvm/IR/BasicBlock.h"
#include "llvm/IR/Constants.h"
#include "llvm/IR/DerivedTypes.h"
#include "llvm/IR/Function.h"
#include "llvm/IR/GlobalValue.h"
#include "llvm/IR/GlobalVariable.h"
#include "llvm/IR/InstrTypes.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/Intrinsics.h"
#include "llvm/IR/Value.h"
#include "llvm/Support/Casting.h"
#include "llvm/Support/ErrorHandling.h"
#include <cstdint>

#include "dynamatic/Support/Attribute.h"
#include "dynamatic/Support/MemoryDependency.h"

#include "llvm/IR/PatternMatch.h"

#define DEBUG_TYPE "translate-llvm-to-std"

/// Returns the corresponding scalar MLIR Type from a given LLVM type
static mlir::Type getMLIRType(llvm::Type *llvmType,
                              mlir::MLIRContext *context) {
  if (llvmType->isIntegerTy()) {
    return mlir::IntegerType::get(context, llvmType->getIntegerBitWidth());
  }
  if (llvmType->isFloatTy()) {
    return mlir::Float32Type::get(context);
  }
  if (llvmType->isDoubleTy()) {
    return mlir::Float64Type::get(context);
  }
  // long double is mapped to F80 in LLVM (we don't have floating point units to
  // handle that).
  if (llvmType->isX86_FP80Ty()) {
    llvm::errs() << "Warning: using x86_fp80 type in MLIR translation. This "
                    "type is not currently supported\n";
    return mlir::Float80Type::get(context);
  }
  if (llvmType->isPointerTy())
    return mlir::IndexType::get(context);
  LLVM_DEBUG(llvm::errs() << "Unhandled LLVM scalar type:\n";);

  llvm::report_fatal_error("Unhandled scalar type");
}

/// NOTE: This is taken literally from "mlir/lib/Target/LLVMIR/ModuleImport.cpp"
///
/// Get a topologically sorted list of blocks for the given function.
/// "for (auto &BB : func)" may give you an instruction before its operand has
/// been visited.
static llvm::SetVector<llvm::BasicBlock *>
getTopologicallySortedBlocks(llvm::Function *func) {
  llvm::SetVector<llvm::BasicBlock *> blocks;
  for (llvm::BasicBlock &bb : *func) {
    if (!blocks.contains(&bb)) {
      llvm::ReversePostOrderTraversal<llvm::BasicBlock *> traversal(&bb);
      blocks.insert(traversal.begin(), traversal.end());
    }
  }

  // NOTE: This condition is triggered when there are basic blocks with
  // self-loops. LLVM IR like this should be considered as malformed and
  // should be rejected.
  assert(blocks.size() == func->size() && "some blocks are not sorted");

  return blocks;
}

static void translateMemDepAndNameAttrs(llvm::Instruction *inst, Operation *op,
                                        MLIRContext &ctx, OpBuilder &builder) {
  // Dynamatic marks memory dependency as metadata nodes in LLVM IR. This
  // function convert them to the corresponding MLIR attributes in MLIR.
  // TODOs:
  // - Separate the handling for "handshake.name" and "deps"
  // - Put MemoryDependency.h to this translation tool
  if (auto depData = LLVMMemDependency::fromLLVMInstruction(inst);
      depData.has_value()) {
    std::string opName = depData.value().name;
    SmallVector<dynamatic::handshake::MemDependenceAttr> deps =
        depData.value().getMemoryDependenceAttrs(ctx);
    op->setAttr(StringRef(dynamatic::NameAnalysis::ATTR_NAME),
                builder.getStringAttr(opName));
    if (!deps.empty()) {
      dynamatic::setDialectAttr<dynamatic::handshake::MemDependenceArrayAttr>(
          op, &ctx, deps);
    }
  }
}

static void
convertInitializerToDenseElemAttrRecursive(llvm::Constant *constValue,
                                           SmallVector<mlir::Attribute> &values,
                                           const mlir::Type &baseMLIRElemType);

// Unlike LLVM, in MLIR the dense data array itself doesn't have a particular
// shape, so we need to do this flattening conversion for multidimensional
// arrays.
//
// Converts a LLVM IR multidimension array initialization constant data into an
// 1D MLIR dense array in row major. This function recursively visits the
// dimensions and push the scalar elements into a flat array (values).
static DenseElementsAttr
convertInitializerToDenseElemAttr(llvm::GlobalVariable *globVar,
                                  MLIRContext *ctx) {
  auto *baseElementType = globVar->getInitializer()->getType();
  SmallVector<int64_t> shape;
  int64_t numElems = 1;
  while (baseElementType->isArrayTy()) {
    int64_t numElemCurrDim = baseElementType->getArrayNumElements();
    shape.push_back(numElemCurrDim);
    baseElementType = baseElementType->getArrayElementType();
    numElems *= numElemCurrDim;
  }
  auto baseMLIRElemType = getMLIRType(baseElementType, ctx);
  SmallVector<mlir::Attribute> values;
  values.reserve(numElems);
  convertInitializerToDenseElemAttrRecursive(globVar->getInitializer(), values,
                                             baseMLIRElemType);

  return mlir::DenseElementsAttr::get(
      mlir::RankedTensorType::get(/*shape = */ {numElems}, baseMLIRElemType),
      values);
}

// Find the base address associated with the LLVM value using
// getUnderlyingObjects(...). This raises an error if the ptr can be the result
// of merging between two base addresses.
static const llvm::Value *findBase(llvm::Value *ptr) {
  llvm::SmallVector<const llvm::Value *, 2> baseArray;
  getUnderlyingObjects(ptr, baseArray);
  if (baseArray.empty()) {
    llvm::report_fatal_error(
        "Cannot determine the base array of the load operation! Aborting...");
  } else if (baseArray.size() > 1) {
    LLVM_DEBUG({
      llvm::errs()
          << "The index value is calculated from multiple base addresses!\n";
      llvm::errs() << "List of addresses:\n";
      for (const auto *addr : baseArray) {
        // Use print() since dump() is unavailable in release builds of LLVM
        addr->print(llvm::errs());
        llvm::errs() << "\n";
      }
    });
    llvm::report_fatal_error(
        "The index value is calculated from multiple distinct base "
        "addresses. This is a currently unsupported IR construction.");
  }
  return baseArray[0];
}

void convertInitializerToDenseElemAttrRecursive(
    llvm::Constant *constValue, SmallVector<mlir::Attribute> &values,
    const mlir::Type &baseMLIRElemType) {
  auto *arrType = llvm::dyn_cast<llvm::ArrayType>(constValue->getType());
  for (unsigned i = 0; i < arrType->getNumElements(); ++i) {
    auto *elem = constValue->getAggregateElement(i);
    if (auto *constInt = llvm::dyn_cast<llvm::ConstantInt>(elem)) {
      values.push_back(
          mlir::IntegerAttr::get(baseMLIRElemType, constInt->getSExtValue()));
    } else if (auto *constFloat = llvm::dyn_cast<llvm::ConstantFP>(elem)) {
      values.push_back(
          mlir::FloatAttr::get(baseMLIRElemType, constFloat->getValueAPF()));
    } else if (llvm::isa<llvm::ConstantDataArray, llvm::ConstantAggregateZero>(
                   elem)) {
      // NOTE: llvm might use ConstantAggregateZero when the whole array is
      // initialized as 0, which is why we need to allow for both a
      // ConstantDataArray or ConstantAggregateZero
      convertInitializerToDenseElemAttrRecursive(elem, values,
                                                 baseMLIRElemType);
    } else {
      llvm::report_fatal_error("Unhandled base element type.");
    }
  }
}

void TranslateLLVMToStd::translateLLVMModule() {
  translateGlobalVars();

  bool foundFuncName = false;

  for (auto &f : llvmModule->functions()) {
    if (f.isDeclaration())
      continue;

    if (f.getName() != funcName)
      continue;

    foundFuncName = true;
    translateFunction(&f);
  }

  if (not foundFuncName) {
    std::string errMsg =
        "Expected top-level function \"" + this->funcName.str() +
        "\" is not found in the LLVM module. Please check if "
        "the C source code contains a function called \"" +
        this->funcName.str() +
        "\". Note that Dynamatic assumes that the top-level function has the "
        "same name as the filename of the C code.";
    llvm::report_fatal_error(StringRef(errMsg));
  }
}

void TranslateLLVMToStd::translateFunction(llvm::Function *llvmFunc) {

  SmallVector<mlir::Type> argTypes =
      getFuncArgTypes(llvmFunc->getName().str(), argMap, builder);

  builder.setInsertionPointToEnd(mlirModule.getBody());

  SmallVector<mlir::Type> resTypes;

  if (!llvmFunc->getReturnType()->isVoidTy()) {
    resTypes.push_back(getMLIRType(llvmFunc->getReturnType(), ctx));
  }

  auto funcType = builder.getFunctionType(argTypes, resTypes);
  auto funcOp = func::FuncOp::create(builder, builder.getUnknownLoc(),
                                     llvmFunc->getName(), funcType);

  initializeBlocksAndBlockMapping(llvmFunc, funcOp);

  auto &entryBlock = funcOp.getBody().front();
  builder.setInsertionPointToStart(&entryBlock);

  createConstants(llvmFunc);
  createGetGlobals(llvmFunc);

  llvm::SetVector<llvm::BasicBlock *> blocks =
      getTopologicallySortedBlocks(llvmFunc);
  for (auto *block : blocks) {
    builder.setInsertionPointToEnd(blockMap[block]);
    for (auto &inst : *block) {
      translateInstruction(&inst);
    }
  }
}

void TranslateLLVMToStd::translateGlobalVars() {
  builder.setInsertionPointToEnd(mlirModule.getBody());
  for (auto &constant : llvmModule->global_values()) {

    auto *globalVar = dyn_cast<llvm::GlobalVariable>(&constant);

    if (!globalVar || /* e.g., stderr */ globalVar->isDeclaration())
      continue;

    auto *baseElemType = globalVar->getValueType();
    int64_t numElements = 1;
    while (baseElemType->isArrayTy()) {
      numElements *= baseElemType->getArrayNumElements();
      baseElemType = baseElemType->getArrayElementType();
    }

    auto baseMLIRElemType = getMLIRType(baseElemType, ctx);
    auto memrefType =
        MemRefType::get(/* shape = */ {numElements}, baseMLIRElemType);

    StringRef symName = constant.getName();
    StringAttr symNameAttr = StringAttr::get(ctx, Twine(symName));
    // TODO: handling public visibility? Maybe we don't care about this?
    StringAttr visibilityAttr = StringAttr::get(ctx, Twine("private"));
    TypeAttr typeAttr = TypeAttr::get(memrefType);
    UnitAttr isConstantAttr = UnitAttr::get(ctx);
    // Alignment of the global in bytes: its address is a multiple of it. A
    // global without an alignment gets 1, i.e., it can start at any address.
    // The value does not affect the circuit: the lowering to Handshake erases
    // the globals and only keeps their initial values, as the contents of the
    // memories accessed by the circuit
    IntegerAttr alignmentAttr =
        builder.getI64IntegerAttr(globalVar->getAlign().valueOrOne().value());
    DenseElementsAttr initialValueAttr;

    if (globalVar->hasInitializer()) {
      initialValueAttr = convertInitializerToDenseElemAttr(globalVar, ctx);
    }

    auto globalOp = memref::GlobalOp::create(
        builder,
        // clang-format off
        UnknownLoc::get(ctx),
        symNameAttr,
        visibilityAttr,
        typeAttr,
        initialValueAttr,
        isConstantAttr,
        alignmentAttr
        // clang-format on
    );
    globalValToGlobalOpMap[&constant] = globalOp;
  }
}

void TranslateLLVMToStd::translateInstruction(llvm::Instruction *inst) {
  Location loc = UnknownLoc::get(ctx);
  if (auto *binaryOp = dyn_cast<llvm::BinaryOperator>(inst)) {
    translateBinaryInst(binaryOp);
  } else if (auto *castOp = dyn_cast<llvm::CastInst>(inst)) {
    translateCastInst(castOp);
  } else if (auto *gepInst = dyn_cast<llvm::GetElementPtrInst>(inst)) {
    translateGEPInst(gepInst);
  } else if (auto *loadInst = dyn_cast<llvm::LoadInst>(inst)) {
    translateLoadInst(loadInst);
  } else if (auto *storeInst = dyn_cast<llvm::StoreInst>(inst)) {
    translateStoreInst(storeInst);
  } else if (auto *icmpInst = dyn_cast<llvm::ICmpInst>(inst)) {
    translateICmpInst(icmpInst);
  } else if (auto *fcmpInst = dyn_cast<FCmpInst>(inst)) {
    translateFCmpInst(fcmpInst);
  } else if (auto *selInst = dyn_cast<llvm::SelectInst>(inst)) {
    mlir::Value condition = valueMap[selInst->getOperand(0)];
    mlir::Value trueOperand = valueMap[selInst->getOperand(1)];
    mlir::Value falseOperand = valueMap[selInst->getOperand(2)];
    mlir::Type resType = getMLIRType(selInst->getType(), ctx);
    naiveTranslation<arith::SelectOp>(
        // clang-format off
        resType,
        {condition, trueOperand, falseOperand},
        selInst
        // clang-format on
    );
  } else if (auto *branchInst = dyn_cast<llvm::UncondBrInst>(inst)) {
    translateBranchInst(branchInst);
  } else if (auto *branchInst = dyn_cast<llvm::CondBrInst>(inst)) {
    translateBranchInst(branchInst);
  } else if (auto *allocaOp = dyn_cast<llvm::AllocaInst>(inst)) {
    translateAllocaInst(allocaOp);
  } else if (auto *returnOp = dyn_cast<llvm::ReturnInst>(inst)) {
    if (returnOp->getNumOperands() == 1) {
      mlir::Value arg = valueMap[inst->getOperand(0)];
      func::ReturnOp::create(builder, loc, arg);
    } else {
      func::ReturnOp::create(builder, loc);
    }
  } else if (isa<llvm::PHINode>(inst)) {
    // At this stage, Phi nodes are all converted to the block arguments
    return;
  } else if (auto *callInst = dyn_cast<llvm::CallInst>(inst)) {
    translateCallInst(callInst);
  } else if (inst->getOpcode() == Instruction::FNeg) {
    naiveTranslation<arith::NegFOp>(getMLIRType(inst->getType(), ctx),
                                    valueMap[inst->getOperand(0)], inst);
  } else if (auto *freezeInst = dyn_cast<FreezeInst>(inst)) {
    // Freeze instruction is a NOP for us as we don't propagate poison values
    valueMap[inst] = valueMap[freezeInst->getOperand(0)];
  } else {
    llvm_unreachable("Not implemented");
  }
}

SmallVector<mlir::Value>
TranslateLLVMToStd::getBranchOperandsForCFGEdge(BasicBlock *currBB,
                                                BasicBlock *nextBB) {
  SmallVector<mlir::Value> operands;
  for (PHINode &phi : nextBB->phis()) {
    mlir::Value argument = valueMap[phi.getIncomingValueForBlock(currBB)];
    if (argument) {
      operands.push_back(argument);
    } else {
      // The value is an undef (usually they can be canonicalized away)
      mlir::Value undefarg = LLVM::UndefOp::create(
          builder, UnknownLoc::get(ctx), valueMap[&phi].getType());
      operands.push_back(undefarg);
    }
  }
  return operands;
}

void TranslateLLVMToStd::initializeBlocksAndBlockMapping(
    llvm::Function *llvmFunc, func::FuncOp funcOp) {
  // Convert the entry block (specially handled, because its arguments are also
  // the function arguments). NOTE: "funcOp.addEntryBlock()" automatically adds
  // the block arguments of the first block according to the predefined function
  // signiture.
  Block *entryBlock = funcOp.addEntryBlock();
  BasicBlock &entryBB = llvmFunc->getEntryBlock();
  blockMap[&entryBB] = entryBlock;

  if (llvmFunc->arg_size() != entryBlock->getNumArguments()) {
    llvm_unreachable(
        "Inferred fewer arguments for MLIR function! The original "
        "C function potentially contains unhandled argument types.");
  }

  builder.setInsertionPointToStart(entryBlock);

  for (auto [llvmArg, mlirArg] :
       llvm::zip_equal(llvmFunc->args(), entryBlock->getArguments())) {
    if (isa<MemRefType>(mlirArg.getType())) {
      // We use the contract "pointers are in reality represented
      // as an index offset to some base that we find via analysis later".
      //
      // In this case valueMap[&llvmArg] contains a zero index
      // value for the select and any other pointer operation as part of
      // translation the llvm::Argument and then allow the rest of the
      // pointer-related lowerings to always assume "llvm pointers are index
      // values that are the accumulated offsets to base"
      valueMap[&llvmArg] = arith::ConstantOp::create(
          builder, UnknownLoc::get(ctx), builder.getIndexAttr(0));
    } else {
      valueMap[&llvmArg] = mlirArg;
    }

    // Remember the type of base address
    this->llvmPtrToMemRefMap[&llvmArg] = mlirArg;
  }

  // Remaining basic blocks
  for (BasicBlock &bb : drop_begin(*llvmFunc)) {
    auto *block = funcOp.addBlock();
    assert(!blockMap.count(&bb));
    blockMap[&bb] = block;
    for (auto &phi : bb.phis()) {
      auto argType = getMLIRType(phi.getType(), ctx);
      auto mlirArg = block->addArgument(argType, mlir::UnknownLoc::get(ctx));
      valueMap[&phi] = mlirArg;
    }
  }
}

void TranslateLLVMToStd::createConstants(llvm::Function *llvmFunc) {
  for (auto &block : *llvmFunc) {
    for (auto &inst : block) {
      for (unsigned i = 0; i < inst.getNumOperands(); ++i) {

        Location loc = UnknownLoc::get(ctx);
        llvm::Value *val = inst.getOperand(i);

        // NOTE: llvm use the same pointer for multiple uses of the same
        // constant, therefore we don't need to add it twice.
        if (!isa<llvm::Constant>(val) || valueMap.count(val)) {
          continue;
        }

        if (auto *intConst = dyn_cast<ConstantInt>(val)) {
          APInt intVal = intConst->getValue();
          auto constOp = arith::ConstantIntOp::create(
              builder, loc, intVal.getSExtValue(), intVal.getBitWidth());
          valueMap[val] = constOp->getResult(0);
          loc = constOp->getLoc();
        }

        if (auto *floatConst = dyn_cast<llvm::ConstantFP>(val)) {
          const APFloat &floatVal = floatConst->getValue();
          if (&floatVal.getSemantics() == &llvm::APFloat::IEEEsingle()) {
            auto constOp = arith::ConstantFloatOp::create(
                builder, loc, builder.getF32Type(), floatVal);
            valueMap[val] = constOp->getResult(0);
            loc = constOp->getLoc();
          } else if (&floatVal.getSemantics() == &llvm::APFloat::IEEEdouble()) {
            auto constOp = arith::ConstantFloatOp::create(
                builder, loc, builder.getF64Type(), floatVal);
            valueMap[val] = constOp->getResult(0);
            loc = constOp->getLoc();
          }
        }
      }
    }
  }
}

void TranslateLLVMToStd::createGetGlobals(llvm::Function *llvmFunc) {
  for (auto &block : *llvmFunc) {
    for (auto &inst : block) {
      for (unsigned i = 0; i < inst.getNumOperands(); ++i) {

        Location loc = UnknownLoc::get(ctx);
        llvm::Value *val = inst.getOperand(i);

        if (auto *globalVar = dyn_cast<llvm::GlobalVariable>(val)) {

          auto globalOp = globalValToGlobalOpMap[globalVar];

          auto memrefType = globalOp.getType();

          auto getGlobalOp = memref::GetGlobalOp::create(
              builder, loc, memrefType, globalOp.getSymName());

          // We use the contract "pointers are in reality represented
          // as an index offset to some base that we find via analysis later".
          //
          // In this case valueMap[val] contains a zero index
          // value for the select and any other pointer operation as part of
          // translation the llvm::Argument and then allow the rest of the
          // pointer-related lowerings to always assume "llvm pointers are index
          // values that are the accumulated offsets to base"
          valueMap[val] = arith::ConstantOp::create(
              builder, UnknownLoc::get(ctx), builder.getIndexAttr(0));
          // Remember the corrsponding memref of base address
          auto getGlobalOpMemref = getGlobalOp.getResult();
          this->llvmPtrToMemRefMap[val] = getGlobalOpMemref;
        }
      }
    }
  }
}

void TranslateLLVMToStd::translateBinaryInst(llvm::BinaryOperator *inst) {
  mlir::Value lhs = valueMap[inst->getOperand(0)];
  mlir::Value rhs = valueMap[inst->getOperand(1)];
  mlir::Type resType = getMLIRType(inst->getType(), ctx);
  switch (inst->getOpcode()) {
    // clang-format off
    case Instruction::Add:  naiveTranslation<arith::AddIOp>( resType,  {lhs, rhs}, inst); break;
    case Instruction::Sub:  naiveTranslation<arith::SubIOp>( resType,  {lhs, rhs}, inst); break;
    case Instruction::Mul:  naiveTranslation<arith::MulIOp>( resType,  {lhs, rhs}, inst); break;
    case Instruction::UDiv: naiveTranslation<arith::DivUIOp>( resType,  {lhs, rhs}, inst); break;
    case Instruction::SDiv: naiveTranslation<arith::DivSIOp>( resType,  {lhs, rhs}, inst); break;
    case Instruction::SRem: naiveTranslation<arith::RemSIOp>( resType,  {lhs, rhs}, inst); break;
    case Instruction::URem: naiveTranslation<arith::RemUIOp>( resType,  {lhs, rhs}, inst); break;
    case Instruction::FAdd: naiveTranslation<arith::AddFOp>( resType,  {lhs, rhs}, inst); break;
    case Instruction::FSub: naiveTranslation<arith::SubFOp>( resType,  {lhs, rhs}, inst); break;
    case Instruction::FDiv: naiveTranslation<arith::DivFOp>( resType,  {lhs, rhs}, inst); break;
    case Instruction::FMul: naiveTranslation<arith::MulFOp>( resType,  {lhs, rhs}, inst); break;
    case Instruction::Shl:  naiveTranslation<arith::ShLIOp>( resType,  {lhs, rhs}, inst); break;
    case Instruction::AShr: naiveTranslation<arith::ShRSIOp>( resType, {lhs, rhs}, inst); break;
    case Instruction::LShr: naiveTranslation<arith::ShRUIOp>( resType, {lhs, rhs}, inst); break;
    case Instruction::And:  naiveTranslation<arith::AndIOp>( resType, {lhs, rhs}, inst); break;
    case Instruction::Or:   naiveTranslation<arith::OrIOp>( resType, {lhs, rhs}, inst); break;
    case Instruction::Xor:  naiveTranslation<arith::XOrIOp>( resType, {lhs, rhs}, inst); break;
    // clang-format on
  default: {
    llvm::errs() << "Not yet handled binary operation type "
                 << inst->getOpcodeName() << "\n";
    llvm_unreachable("Not handled operation type");
  }
  }
}

void TranslateLLVMToStd::translateCastInst(llvm::CastInst *inst) {
  mlir::Value arg = valueMap[inst->getOperand(0)];
  mlir::Type resType = getMLIRType(inst->getType(), ctx);

  switch (inst->getOpcode()) {
    // clang-format off
    case Instruction::ZExt:    naiveTranslation<arith::ExtUIOp>( resType, {arg}, inst); break;
    case Instruction::SExt:    naiveTranslation<arith::ExtSIOp>( resType, {arg}, inst); break;
    case Instruction::FPExt:   naiveTranslation<arith::ExtFOp>( resType, {arg}, inst); break;
    case Instruction::Trunc:   naiveTranslation<arith::TruncIOp>( resType, {arg}, inst); break;
    case Instruction::FPTrunc: naiveTranslation<arith::TruncFOp>( resType, {arg}, inst); break;
    case Instruction::SIToFP:  naiveTranslation<arith::SIToFPOp>( resType, {arg}, inst); break;
    case Instruction::FPToSI:  naiveTranslation<arith::FPToSIOp>( resType, {arg}, inst); break;
    case Instruction::FPToUI:  naiveTranslation<arith::FPToUIOp>( resType, {arg}, inst); break;
    case Instruction::UIToFP:  naiveTranslation<arith::UIToFPOp>( resType, {arg}, inst); break;
    // clang-format on
  default: {
    llvm::errs() << "Not yet handled unary operation type "
                 << inst->getOpcodeName() << "\n";
    llvm_unreachable("Not implemented");
  }
  }
}

void TranslateLLVMToStd::translateICmpInst(llvm::ICmpInst *inst) {
  mlir::Value lhs = valueMap[inst->getOperand(0)];
  mlir::Value rhs = valueMap[inst->getOperand(1)];
  arith::CmpIPredicate predicate;
  switch (inst->getPredicate()) {
    // clang-format off
    case llvm::CmpInst::Predicate::ICMP_EQ:  predicate = arith::CmpIPredicate::eq;  break;
    case llvm::CmpInst::Predicate::ICMP_NE:  predicate = arith::CmpIPredicate::ne;  break;
    case llvm::CmpInst::Predicate::ICMP_UGT: predicate = arith::CmpIPredicate::ugt; break;
    case llvm::CmpInst::Predicate::ICMP_UGE: predicate = arith::CmpIPredicate::uge; break;
    case llvm::CmpInst::Predicate::ICMP_ULT: predicate = arith::CmpIPredicate::ult; break;
    case llvm::CmpInst::Predicate::ICMP_ULE: predicate = arith::CmpIPredicate::ule; break;
    case llvm::CmpInst::Predicate::ICMP_SGT: predicate = arith::CmpIPredicate::sgt; break;
    case llvm::CmpInst::Predicate::ICMP_SGE: predicate = arith::CmpIPredicate::sge; break;
    case llvm::CmpInst::Predicate::ICMP_SLT: predicate = arith::CmpIPredicate::slt; break;
    case llvm::CmpInst::Predicate::ICMP_SLE: predicate = arith::CmpIPredicate::sle; break;

    default: llvm_unreachable("Unsupported ICMP predicate");
    // clang-format on
  }

  auto op =
      arith::CmpIOp::create(builder, UnknownLoc::get(ctx), predicate, lhs, rhs);
  valueMap[inst] = op->getResult(0);
}

void TranslateLLVMToStd::translateFCmpInst(llvm::FCmpInst *inst) {
  mlir::Value lhs = valueMap[inst->getOperand(0)];
  mlir::Value rhs = valueMap[inst->getOperand(1)];
  arith::CmpFPredicate predicate;
  switch (inst->getPredicate()) {
    // clang-format off
    case llvm::CmpInst::FCMP_OEQ: predicate = arith::CmpFPredicate::OEQ; break;
    case llvm::CmpInst::FCMP_OGT: predicate = arith::CmpFPredicate::OGT; break;
    case llvm::CmpInst::FCMP_OGE: predicate = arith::CmpFPredicate::OGE; break;
    case llvm::CmpInst::FCMP_OLT: predicate = arith::CmpFPredicate::OLT; break;
    case llvm::CmpInst::FCMP_OLE: predicate = arith::CmpFPredicate::OLE; break;
    case llvm::CmpInst::FCMP_ONE: predicate = arith::CmpFPredicate::ONE; break;
    case llvm::CmpInst::FCMP_ORD: predicate = arith::CmpFPredicate::ORD; break;
    case llvm::CmpInst::FCMP_UNO: predicate = arith::CmpFPredicate::UNO; break;
    case llvm::CmpInst::FCMP_UEQ: predicate = arith::CmpFPredicate::UEQ; break;
    case llvm::CmpInst::FCMP_UGT: predicate = arith::CmpFPredicate::UGT; break;
    case llvm::CmpInst::FCMP_UGE: predicate = arith::CmpFPredicate::UGE; break;
    case llvm::CmpInst::FCMP_ULT: predicate = arith::CmpFPredicate::ULT; break;
    case llvm::CmpInst::FCMP_ULE: predicate = arith::CmpFPredicate::ULE; break;
    case llvm::CmpInst::FCMP_UNE: predicate = arith::CmpFPredicate::UNE; break;
    case llvm::CmpInst::FCMP_FALSE: predicate = arith::CmpFPredicate::AlwaysFalse; break;
    case llvm::CmpInst::FCMP_TRUE:  predicate = arith::CmpFPredicate::AlwaysTrue; break;

    default: llvm_unreachable("Unsupported FCMP predicate");
    // clang-format on
  }
  auto op =
      arith::CmpFOp::create(builder, UnknownLoc::get(ctx), predicate, lhs, rhs);
  valueMap[inst] = op->getResult(0);
}

/// NOTE: Assumes that the canonicalize-geps pass (CanonicalizeGEPs.cpp) ran
/// before: each GEP has a single index, the offset from its base pointer with
/// the arrays flattened in row-major order.
void TranslateLLVMToStd::translateGEPInst(llvm::GetElementPtrInst *gepInst) {
  assert(gepInst->getNumIndices() == 1 &&
         !isa<llvm::GetElementPtrInst>(gepInst->getPointerOperand()) &&
         "GEP is not canonical, run canonicalize-geps before");

  // The GEP instruction calculates the index that the load/store need to use
  // the access memory. The memory is flattened into a 1D memref, whose elements
  // the translated index counts.
  llvm::Value *gepIndex = *gepInst->idx_begin();
  mlir::Value mlirIndexValue = valueMap[gepIndex];

  const llvm::Value *baseAddressLLVM = findBase(gepInst->getPointerOperand());

  // The GEP's index may count smaller units than the memref's elements: e.g.,
  // "getelementptr i8, ptr %a, i64 %offset" accesses the i32 element
  // %offset / 4. The index is thus converted into a number of memref elements.
  // Sizes are the ones in memory, as given by the data layout (e.g., 16 bits
  // for a 12-bit integer)
  const llvm::DataLayout &dl = gepInst->getModule()->getDataLayout();
  // Number of bits the address advances when the index increases by one
  int64_t offsetBitsPerIndex =
      dl.getTypeAllocSizeInBits(gepInst->getSourceElementType())
          .getFixedValue();
  // Size of the elements of the memref that the GEP accesses (e.g., i32 for
  // "int a[N]"), which the translated index counts
  int64_t memrefElemBitWidth = offsetBitsPerIndex;
  if (auto it = llvmPtrToMemRefMap.find(baseAddressLLVM);
      it != llvmPtrToMemRefMap.end()) {
    mlir::Type elemType =
        cast<MemRefType>(it->second.getType()).getElementType();
    llvm::Type *llvmElemType =
        isa<FloatType>(elemType)
            ? (elemType.isF64() ? llvm::Type::getDoubleTy(gepInst->getContext())
                                : llvm::Type::getFloatTy(gepInst->getContext()))
            : static_cast<llvm::Type *>(llvm::IntegerType::get(
                  gepInst->getContext(), elemType.getIntOrFloatBitWidth()));
    memrefElemBitWidth =
        dl.getTypeAllocSizeInBits(llvmElemType).getFixedValue();
  }

  mlir::Value index;
  if (offsetBitsPerIndex % memrefElemBitWidth != 0) {
    // The index advances by a fraction of a memref element (e.g., by bytes in
    // "getelementptr i8, ptr %a, i64 %offset"). The access is aligned to an
    // element, so the offset is a whole number of elements
    assert(memrefElemBitWidth % offsetBitsPerIndex == 0 &&
           "GEP index offset is not a fraction of the element size");
    int64_t ratio = memrefElemBitWidth / offsetBitsPerIndex;
    assert(llvm::isPowerOf2_64(ratio) &&
           "element size is not a power-of-two multiple of the index offset");
    if (auto *constVal = dyn_cast<Constant>(gepIndex)) {
      int64_t constInt = *constVal->getUniqueInteger().getRawData();
      assert(constInt % ratio == 0 && "Incorrect alignment!");
      index = arith::ConstantOp::create(builder, UnknownLoc::get(ctx),
                                        builder.getIndexAttr(constInt / ratio));
    } else {
      auto shiftValue = arith::ConstantOp::create(
          builder, UnknownLoc::get(ctx),
          builder.getIntegerAttr(mlirIndexValue.getType(),
                                 llvm::Log2_64(ratio)));
      index = arith::ShRUIOp::create(builder, UnknownLoc::get(ctx),
                                     mlirIndexValue, shiftValue);
    }
  } else {
    // canonicalize-geps flattened the index into memref elements
    assert(offsetBitsPerIndex == memrefElemBitWidth &&
           "GEP index does not count the memref's elements");
    index = mlirIndexValue;
  }

  // The users of the GEP (e.g., loads, stores, selects) expect an index
  if (!isa<IndexType>(index.getType()))
    index = arith::IndexCastOp::create(builder, UnknownLoc::get(ctx),
                                       builder.getIndexType(), index);
  valueMap[gepInst] = index;
}

void TranslateLLVMToStd::translateBranchInst(llvm::UncondBrInst *inst) {
  BasicBlock *currLLVMBB = inst->getParent();
  BasicBlock *nextLLVMBB = inst->getSuccessor();
  auto branchOprds = getBranchOperandsForCFGEdge(currLLVMBB, nextLLVMBB);
  cf::BranchOp::create(builder, UnknownLoc::get(ctx), blockMap[nextLLVMBB],
                       branchOprds);
}

void TranslateLLVMToStd::translateBranchInst(llvm::CondBrInst *inst) {
  BasicBlock *currLLVMBB = inst->getParent();
  BasicBlock *trueDestBB = inst->getSuccessor(0);
  BasicBlock *falseDestBB = inst->getSuccessor(1);
  SmallVector<mlir::Value> falseOperands =
      getBranchOperandsForCFGEdge(currLLVMBB, falseDestBB);
  SmallVector<mlir::Value> trueOperands =
      getBranchOperandsForCFGEdge(currLLVMBB, trueDestBB);
  mlir::Value condition = valueMap[inst->getCondition()];
  cf::CondBranchOp::create(builder,
                           // clang-format off
      UnknownLoc::get(ctx),
      condition,
      blockMap[trueDestBB],
      trueOperands,
      blockMap[falseDestBB],
      falseOperands
                           // clang-format on
  );
}

void TranslateLLVMToStd::translateLoadInst(llvm::LoadInst *loadInst) {
  mlir::Value memref;
  mlir::Value index = valueMap[loadInst->getPointerOperand()];
  mlir::Type resType = getMLIRType(loadInst->getType(), ctx);

  const llvm::Value *baseAddressLLVM = findBase(loadInst->getPointerOperand());
  memref = llvmPtrToMemRefMap.at(baseAddressLLVM);
  if (baseAddressLLVM != loadInst->getPointerOperand()) {
    // LoadOp needs the index operand to be of index type
    if (!isa<IndexType>(index.getType()))
      index = arith::IndexCastOp::create(builder, UnknownLoc::get(ctx),
                                         builder.getIndexType(), index);
  } else {
    // When a base address is used directly as an operand of any operation,
    // it should be treated as a zero-index value. Here, we create an constant
    // op with value 0.
    index = arith::ConstantOp::create(builder, UnknownLoc::get(ctx),
                                      builder.getIndexAttr(0));
  }

  // An integer may be loaded with a wider type than the memory's elements,
  // which is how clang represents a _BitInt(N) in memory (e.g., i8 for
  // _BitInt(5)): load the element and extend it to the loaded type
  mlir::Type elemType = cast<MemRefType>(memref.getType()).getElementType();
  auto newOp =
      memref::LoadOp::create(builder, UnknownLoc::get(ctx), elemType, memref,
                             /*indices = */ index);
  mlir::Value result = newOp.getResult();
  if (elemType != resType && isa<mlir::IntegerType>(elemType) &&
      isa<mlir::IntegerType>(resType) &&
      elemType.getIntOrFloatBitWidth() < resType.getIntOrFloatBitWidth())
    result =
        arith::ExtUIOp::create(builder, UnknownLoc::get(ctx), resType, result);
  valueMap[loadInst] = result;
  translateMemDepAndNameAttrs(loadInst, newOp, *ctx, builder);
}

void TranslateLLVMToStd::translateStoreInst(llvm::StoreInst *storeInst) {
  mlir::Value memref;
  mlir::Value index = valueMap[storeInst->getPointerOperand()];

  const llvm::Value *baseAddressLLVM = findBase(storeInst->getPointerOperand());
  memref = llvmPtrToMemRefMap.at(baseAddressLLVM);

  if (baseAddressLLVM != storeInst->getPointerOperand()) {
    // StoreOp needs the index operand to be of index type
    if (!isa<IndexType>(index.getType()))
      index = arith::IndexCastOp::create(builder, UnknownLoc::get(ctx),
                                         builder.getIndexType(), index);
  } else {
    // When a base address is used directly as an operand of any operation,
    // it should be treated as a zero-index value. Here, we create an constant
    // op with value 0.
    index = arith::ConstantOp::create(builder, UnknownLoc::get(ctx),
                                      builder.getIndexAttr(0));
  }

  // An integer may be stored with a wider type than the memory's elements (see
  // translateLoadInst): truncate it to the element type
  mlir::Value storeValue = valueMap[storeInst->getValueOperand()];
  mlir::Type elemType = cast<MemRefType>(memref.getType()).getElementType();
  if (storeValue.getType() != elemType && isa<mlir::IntegerType>(elemType) &&
      isa<mlir::IntegerType>(storeValue.getType()) &&
      elemType.getIntOrFloatBitWidth() <
          storeValue.getType().getIntOrFloatBitWidth())
    storeValue = arith::TruncIOp::create(builder, UnknownLoc::get(ctx),
                                         elemType, storeValue);
  auto newOp =
      memref::StoreOp::create(builder, UnknownLoc::get(ctx), storeValue, memref,
                              /*indices = */ index);
  translateMemDepAndNameAttrs(storeInst, newOp, *ctx, builder);
}

void TranslateLLVMToStd::translateAllocaInst(llvm::AllocaInst *allocaInst) {
  Location loc = UnknownLoc::get(ctx);

  // flatten the MD array into 1D
  int64_t arraySize = 1;
  llvm::Type *baseElementType = allocaInst->getAllocatedType();

  while (baseElementType->isArrayTy()) {
    arraySize *= baseElementType->getArrayNumElements();
    baseElementType = baseElementType->getArrayElementType();
  }

  assert(arraySize > 0 && "The size of the array must be positive!");

  auto memrefType = MemRefType::get(/*shape =*/{arraySize},
                                    getMLIRType(baseElementType, ctx));

  auto allocaOp = memref::AllocaOp::create(builder, loc, memrefType);
  // We use the contract "pointers are in reality represented
  // as an index offset to some base that we find via analysis later".
  //
  // In this case valueMap[val] contains a zero index
  // value for the select and any other pointer operation as part of
  // translation the llvm::Argument and then allow the rest of the
  // pointer-related lowerings to always assume "llvm pointers are index
  // values that are the accumulated offsets to base"
  valueMap[allocaInst] = arith::ConstantOp::create(
      builder, UnknownLoc::get(ctx), builder.getIndexAttr(0));

  this->llvmPtrToMemRefMap[allocaInst] = allocaOp.getResult();
}

void TranslateLLVMToStd::translateMemsetIntrinsic(llvm::CallInst *callInst) {
  Function *calledFunc = callInst->getCalledFunction();
  assert(calledFunc);
  assert(calledFunc->getIntrinsicID() == Intrinsic::memset);
  // -- Semantic of the memset intrinsic: --
  //
  // memset(dest : ptr, val : i8, length : i64, isVolatile : i1);
  // TODO: For now, we convert it to a set of stores; maybe in the future it
  // can be implemented using something smarter.
  mlir::Value memref;

  // We will treat dest as memref[offset], and store the specified values there
  // - When the ptr a function argument, the offset is zero.
  // - When the ptr is from a GEP, the offset is the value calculated from
  // there.
  mlir::Value offset;

  if (valueMap.count(callInst->getArgOperand(0)) &&
      isa_and_nonnull<MemRefType>(
          valueMap[callInst->getArgOperand(0)].getType())) {
    // Case: When the ptr operand is a function argument
    //
    // When a base address is used directly as an operand of any operation,
    // it should be treated as a zero-index value. Here, we create an constant
    // op with value 0.
    memref = valueMap[callInst->getArgOperand(0)];
    offset =
        arith::ConstantOp::create(builder, UnknownLoc::get(ctx),
                                  IntegerAttr::get(builder.getIndexType(), 0));
  } else {
    // Normal case
    const llvm::Value *baseAddressLLVM = findBase(callInst->getArgOperand(0));
    memref = llvmPtrToMemRefMap.at(baseAddressLLVM);
    offset = valueMap[callInst->getArgOperand(0)];
  }

  mlir::Value valToSet = valueMap[callInst->getArgOperand(1)];
  if (!valToSet || !isa<mlir::IntegerType>(valToSet.getType()))
    llvm::report_fatal_error(
        "Cannot determine the value to set of the memset intrinsic!");

  assert(valToSet.getType().getIntOrFloatBitWidth() == 8 &&
         "We assume that memset sets values of i8.");

  mlir::Value mlirLengthVal = valueMap[callInst->getArgOperand(2)];
  if (!mlirLengthVal || !isa<mlir::IntegerType>(mlirLengthVal.getType()))
    llvm::report_fatal_error(
        "Cannot determine the length to set of the memset intrinsic!");

  //
  unsigned length = 0;
  if (auto *constLength =
          llvm::dyn_cast<llvm::ConstantInt>(callInst->getArgOperand(2))) {
    length = constLength->getLimitedValue();
  } else {
    llvm::report_fatal_error(
        "Cannot determine the length to set of the memset intrinsic!");
  }

  // Determine:
  // - the value to be stored in the data type of the memref
  // - the number of elements
  auto memrefElemType =
      mlir::cast<MemRefType>(memref.getType()).getElementType();

  unsigned elemWidth = memrefElemType.getIntOrFloatBitWidth();

  // Say we store 1 (in i8) for length 64, with the element type i32
  // Here we need to store 64 * i8 / i32 = 16 elements
  int64_t valueInTargetType = 0;
  assert(elemWidth % 8 == 0 && "");
  if (auto *constInst =
          llvm::dyn_cast<llvm::ConstantInt>(callInst->getArgOperand(1))) {
    auto i8value = constInst->getLimitedValue();

    for (size_t bytePos = 0; bytePos < elemWidth / 8; ++bytePos) {
      valueInTargetType += i8value << (bytePos * 8);
    }
    unsigned numElemsToStore = length * 8 / elemWidth;

    auto valueToSave = arith::ConstantIntOp::create(
        builder, UnknownLoc::get(ctx), valueInTargetType, elemWidth);

    for (size_t elemPos = 0; elemPos < numElemsToStore; ++elemPos) {

      LLVM_DEBUG({
        llvm::errs() << "Converting element position: " << elemPos << "\n";
      });
      auto constIdx = arith::ConstantOp::create(
          builder, UnknownLoc::get(ctx),
          builder.getIntegerAttr(offset.getType(), elemPos));
      // Add the constant op with the offset
      auto offsetPlusPos = arith::AddIOp::create(builder, UnknownLoc::get(ctx),
                                                 offset, constIdx);

      mlir::Value storeIndex = offsetPlusPos;
      if (!isa<IndexType>(offsetPlusPos.getType())) {
        storeIndex =
            arith::IndexCastOp::create(builder, UnknownLoc::get(ctx),
                                       builder.getIndexType(), offsetPlusPos);
      }
      memref::StoreOp::create(builder, UnknownLoc::get(ctx), valueToSave,
                              memref, storeIndex);
    }
  }
}

void TranslateLLVMToStd::translateFunnelShiftIntrinsic(
    llvm::CallInst *callInst) {
  Function *calledFunc = callInst->getCalledFunction();
  assert(calledFunc);
  assert(calledFunc->getIntrinsicID() == Intrinsic::fshl ||
         calledFunc->getIntrinsicID() == Intrinsic::fshr);
  // -- Conversion for LLVM funnel shift intrinsic (llvm.fshl) --
  // Semantic:
  // r = fshl(a, b, c)
  // - concate: Wide = {a : b}
  // - shift to left: Wide <<= c
  // - take msb (same width as a and b)
  //
  // -- Conversion for LLVM funnel shift intrinsic (llvm.fshr) --
  // Semantic:
  // r = fshl(a, b, c)
  // - concate: Wide = {a : b}
  // - shift to right: Wide >>= c
  // - take lsb (same width as a and b)
  //
  // This block handles both.
  mlir::Value a = valueMap[callInst->getArgOperand(0)];
  mlir::Value b = valueMap[callInst->getArgOperand(1)];
  mlir::Value c = valueMap[callInst->getArgOperand(2)];

  unsigned width = a.getType().getIntOrFloatBitWidth();

  assert(a.getType().getIntOrFloatBitWidth() ==
         b.getType().getIntOrFloatBitWidth());

  // 1. Extend to width a + b

  auto aExt = arith::ExtUIOp::create(builder, UnknownLoc::get(ctx),
                                     mlir::IntegerType::get(ctx, width * 2), a);
  auto bExt = arith::ExtUIOp::create(builder, UnknownLoc::get(ctx),
                                     mlir::IntegerType::get(ctx, width * 2), b);
  auto cExt = arith::ExtUIOp::create(builder, UnknownLoc::get(ctx),
                                     mlir::IntegerType::get(ctx, width * 2), c);

  auto constValueWidth =
      arith::ConstantIntOp::create(builder, UnknownLoc::get(ctx), width,
                                   aExt.getType().getIntOrFloatBitWidth());

  // 2. Shift `a` and OR `b`
  auto aShift = arith::ShLIOp::create(builder, UnknownLoc::get(ctx), aExt,
                                      constValueWidth);
  auto aConcatB =
      arith::OrIOp::create(builder, UnknownLoc::get(ctx), aShift, bExt);

  // 3. Shift the wide value by c
  mlir::Value wideShifted;
  mlir::Value resultExt;

  if (calledFunc->getIntrinsicID() == Intrinsic::fshl) {
    wideShifted =
        arith::ShLIOp::create(builder, UnknownLoc::get(ctx), aConcatB, cExt);
    // 4. Take the upper part.
    // - First shift the upper `width` bits to the lsb position
    resultExt = arith::ShRUIOp::create(builder, UnknownLoc::get(ctx),
                                       wideShifted, constValueWidth);
  } else {
    resultExt =
        arith::ShRUIOp::create(builder, UnknownLoc::get(ctx), aConcatB, cExt);
  }

  // - Then truncate the result down to `width`-bit
  auto result =
      arith::TruncIOp::create(builder, UnknownLoc::get(ctx),
                              mlir::IntegerType::get(ctx, width), resultExt);

  valueMap[callInst] = result;
}

void TranslateLLVMToStd::translateCallInst(llvm::CallInst *callInst) {

  Function *calledFunc = callInst->getCalledFunction();
  assert(calledFunc);

  if (calledFunc->getName().starts_with("__dyn_speculate")) {
    handleSpeculateMarker(callInst);
    return;
  }

  if (calledFunc->getName().starts_with("__dyn_predict")) {
    handlePredictMarker(callInst);
    return;
  }

  assert(calledFunc->isIntrinsic() &&
         "Function calls are not currently supported");

  if (calledFunc->getIntrinsicID() == Intrinsic::smax) {
    mlir::Value lhs = valueMap[callInst->getArgOperand(0)];
    mlir::Value rhs = valueMap[callInst->getArgOperand(1)];
    auto retType = getMLIRType(callInst->getType(), ctx);
    naiveTranslation<arith::MaxSIOp>(retType, {lhs, rhs}, callInst);
  } else if (calledFunc->getIntrinsicID() == Intrinsic::umax) {
    mlir::Value lhs = valueMap[callInst->getArgOperand(0)];
    mlir::Value rhs = valueMap[callInst->getArgOperand(1)];
    auto retType = getMLIRType(callInst->getType(), ctx);
    naiveTranslation<arith::MaxUIOp>(retType, {lhs, rhs}, callInst);
  } else if (calledFunc->getIntrinsicID() == Intrinsic::smin) {
    mlir::Value lhs = valueMap[callInst->getArgOperand(0)];
    mlir::Value rhs = valueMap[callInst->getArgOperand(1)];
    auto retType = getMLIRType(callInst->getType(), ctx);
    naiveTranslation<arith::MinSIOp>(retType, {lhs, rhs}, callInst);
  } else if (calledFunc->getIntrinsicID() == Intrinsic::umin) {
    mlir::Value lhs = valueMap[callInst->getArgOperand(0)];
    mlir::Value rhs = valueMap[callInst->getArgOperand(1)];
    auto retType = getMLIRType(callInst->getType(), ctx);
    naiveTranslation<arith::MinUIOp>(retType, {lhs, rhs}, callInst);
  } else if (calledFunc->getIntrinsicID() == Intrinsic::fabs) {
    mlir::Value arg = valueMap[callInst->getArgOperand(0)];
    auto retType = getMLIRType(callInst->getType(), ctx);
    naiveTranslation<math::AbsFOp>(retType, {arg}, callInst);
  } else if (calledFunc->getIntrinsicID() == Intrinsic::abs) {
    mlir::Value arg = valueMap[callInst->getArgOperand(0)];
    auto retType = getMLIRType(callInst->getType(), ctx);
    naiveTranslation<math::AbsIOp>(retType, {arg}, callInst);
  } else if (calledFunc->getIntrinsicID() == Intrinsic::memset) {
    this->translateMemsetIntrinsic(callInst);
  } else if (calledFunc->getIntrinsicID() == Intrinsic::fshl ||
             calledFunc->getIntrinsicID() == Intrinsic::fshr) {
    this->translateFunnelShiftIntrinsic(callInst);
  } else if (calledFunc->getIntrinsicID() == Intrinsic::assume) {
    // An assume op can be simply dropped. It does not have any semantics
    // besides causing undefined behavior.
  } else if (calledFunc->getIntrinsicID() == Intrinsic::bitreverse) {
    mlir::Value operand = valueMap[callInst->getArgOperand(0)];
    if (callInst->getType()->isIntegerTy(1)) {
      // Reversing a single bit does nothing
      valueMap[callInst] = operand;
    } else {
      naiveTranslation<LLVM::BitReverseOp>(
          getMLIRType(callInst->getType(), ctx), {operand}, callInst);
    }
  } else {
    llvm::report_fatal_error(
        "Not implemented llvm intrinsic function handling!");
  }
}

void TranslateLLVMToStd::handleSpeculateMarker(llvm::CallInst *callInst) {

  // try cast arg1 (max_predictions) to a llvm::ConstantInt
  auto *maxPredConst =
      llvm::dyn_cast<llvm::ConstantInt>(callInst->getArgOperand(1));

  // if cast failed, it means we don't have
  // a constant int value for max predictions
  // and so conversion fails
  if (!maxPredConst)
    llvm::report_fatal_error(
        "__dyn_speculate: max_predictions arg is not a ConstantInt");

  // pulling a uint64_t from a llvm::ConstantInt is annoying
  // since they store the value as an APInt (arbitrary precision)
  // getLimitedValue returns a uint64_t clamped to UINT64_MAX
  // so that the conversion doesn't fail if the value is larger
  // than that
  uint64_t maxPred = maxPredConst->getValue().getLimitedValue();

  llvm::StringRef style;
  // using existing llvm utility function
  // to try turn the style arg into a string
  // (handles lots of edge cases of pointers etc.)
  // if it fails, we don't have a constant string
  // for the speculation style
  // and so conversion fails
  if (!llvm::getConstantStringInfo(callInst->getArgOperand(2), style))
    llvm::report_fatal_error(
        "__dyn_speculate: style arg is not a constant C string");

  // get the value we want to speculate on
  llvm::Value *specVal = callInst->getArgOperand(0);

  // Warn if the value has other users besides this call.
  // LLVM does some weird duplication stuff sometimes
  // to do more aggressive folding
  if (specVal->getNumUses() > 1)
    llvm::errs() << "Warning: __dyn_speculate input has "
                 << specVal->getNumUses()
                 << " users; consumers other than the spec call will bypass "
                    "the producer_output_attr_marker and not be marked for "
                    "speculation\n";

  // find the producer of the variable
  // inside our internal valueMap structure
  auto it = valueMap.find(specVal);

  // if we don't find the value to speculate on
  // conversion fails
  if (it == valueMap.end())
    llvm::report_fatal_error("__dyn_speculate: arg0 not found in valueMap");
  // actually get the cf value
  mlir::Value v = it->second;

  // Build the speculation edge attribute
  // which is a dictionary attr with
  // {"max_predictions" : max_predictions, "style" : style}
  // based on the real extracted values
  mlir::DictionaryAttr specAttr = mlir::DictionaryAttr::get(
      ctx, {builder.getNamedAttr("max_predictions",
                                 builder.getI64IntegerAttr(maxPred)),
            builder.getNamedAttr("style", builder.getStringAttr(style))});

  // Build the OperationState that we use to build
  // an unregistered op with the dictionary attr on it.
  // MLIR allows you to create operations of an unknown type
  // (i.e. op types it knows nothing about)
  // as long as the serialized form gives enough info,
  // which is enough for our purposes here.
  // So this op is never actually defined anywhere
  // and the op type is "dynamatic.producer_output_attr_marker"
  mlir::OperationState markerState(
      v.getLoc(),
      mlir::OperationName("dynamatic.producer_output_attr_marker", ctx));
  // single input
  markerState.addOperands(v);
  // return type is the same as the input type
  markerState.addTypes(v.getType());
  // has the dictionary attribute in the attribute dict
  // under the name "dynamatic.speculate"
  markerState.attributes.append("dynamatic.speculate", specAttr);

  // Actually build the operation
  mlir::Operation *markerOp = builder.create(markerState);
  // And have any op which consumes the
  // speculator function's output use
  // the output of our edge attr op
  valueMap[callInst] = markerOp->getResult(0);
}

void TranslateLLVMToStd::handlePredictMarker(llvm::CallInst *callInst) {

  // try to get the string info
  llvm::StringRef valuesStr;
  if (!llvm::getConstantStringInfo(callInst->getArgOperand(1), valuesStr))
    llvm::report_fatal_error(
        "__dyn_predict: values arg is not a constant C string");

  // try to get the string start or end for location
  llvm::StringRef location;
  if (!llvm::getConstantStringInfo(callInst->getArgOperand(2), location))
    llvm::report_fatal_error(
        "__dyn_predict: location arg is not a constant C string");

  // try to get the marker value
  auto markerValueConst =
      llvm::dyn_cast<llvm::ConstantInt>(callInst->getArgOperand(3));
  if (!markerValueConst)
    llvm::report_fatal_error("__dyn_predict: marker arg is not a ConstantInt");
  uint64_t markerValue = markerValueConst->getValue().getLimitedValue();

  llvm::StringRef typeStr;
  if (!llvm::getConstantStringInfo(callInst->getArgOperand(4), typeStr))
    llvm::report_fatal_error(
        "__dyn_predict: type arg is not a constant C string");

  // get the value we want to predict
  llvm::Value *predVar = callInst->getArgOperand(0);

  // Warn if the value has other users besides this call.
  // LLVM does some weird duplication stuff sometimes
  // to do more aggressive folding
  // TODO: now it might really be unnecessary
  if (predVar->getNumUses() > 1)
    llvm::errs() << "Warning: __dyn_predict input has " << predVar->getNumUses()
                 << " users; consumers other than the pred call will bypass "
                    "the producer_output_attr_marker and not be marked for "
                    "prediction\n";

  auto it = valueMap.find(predVar);
  if (it == valueMap.end())
    llvm::report_fatal_error("__dyn_predict: variable not found in valueMap");
  // actually get the cf value
  mlir::Value v = it->second;

  // Build the actual attribute
  mlir::DictionaryAttr predAttr = mlir::DictionaryAttr::get(
      ctx,
      {builder.getNamedAttr("values", builder.getStringAttr(valuesStr)),
       builder.getNamedAttr("location", builder.getStringAttr(location)),
       builder.getNamedAttr("marker", builder.getI32IntegerAttr(markerValue)),
       builder.getNamedAttr("type", builder.getStringAttr(typeStr))});

  // build the operationstate that is used for the unregistered op
  mlir::OperationState markerState(
      v.getLoc(), mlir::OperationName("dynamatic.prediction_marker", ctx));

  markerState.addOperands(v);
  markerState.addTypes(v.getType());
  markerState.attributes.append("dynamatic.predict", predAttr);

  // actually build the operation
  mlir::Operation *markerOp = builder.create(markerState);
  valueMap[callInst] = markerOp->getResult(0);
}
