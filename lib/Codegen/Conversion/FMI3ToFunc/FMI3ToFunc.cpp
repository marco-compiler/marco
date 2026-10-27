#include "marco/Codegen/Conversion/FMI3ToFunc/FMI3ToFunc.h"
#include "marco/Dialect/FMI3/IR/Dialect.h"
#include "marco/Dialect/BaseModelica/IR/Dialect.h"
#include "mlir/Conversion/LLVMCommon/Pattern.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlowOps.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/Transforms/DialectConversion.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"

namespace mlir {
#define GEN_PASS_DEF_FMI3TOFUNCCONVERSIONPASS
#include "marco/Codegen/Conversion/Passes.h.inc"
} // namespace mlir

using namespace ::mlir::fmi3;

namespace {
  static std::string getGetVariableFuncName(uint32_t vr) {
    return "fmi3_get_" + std::to_string(vr);
  }
}

namespace {
/// Generic rewrite pattern that provides some utility functions.
template <typename Op>
class FMI3OpRewritePattern : public mlir::OpRewritePattern<Op> {
public:
  using mlir::OpRewritePattern<Op>::OpRewritePattern;

protected:
  mlir::Value createGlobalString(mlir::OpBuilder &builder, mlir::Location loc,
                                 mlir::ModuleOp moduleOp, mlir::StringRef name,
                                 mlir::StringRef value) const {
    mlir::LLVM::GlobalOp global;

    {
      // Create the global at the entry of the module.
      mlir::OpBuilder::InsertionGuard insertGuard(builder);
      builder.setInsertionPointToStart(moduleOp.getBody());

      auto type = mlir::LLVM::LLVMArrayType::get(
          mlir::IntegerType::get(builder.getContext(), 8), value.size() + 1);

      global = builder.create<mlir::LLVM::GlobalOp>(
          loc, type, true, mlir::LLVM::Linkage::Internal, name,
          builder.getStringAttr(
              llvm::StringRef(value.data(), value.size() + 1)));
    }

    // Get the pointer to the first character of the global string.
    mlir::Value globalPtr =
        builder.create<mlir::LLVM::AddressOfOp>(loc, global);

    mlir::Type type = mlir::LLVM::LLVMArrayType::get(
        mlir::IntegerType::get(builder.getContext(), 8), value.size() + 1);

    return builder.create<mlir::LLVM::GEPOp>(
        loc, mlir::LLVM::LLVMPointerType::get(builder.getContext()), type,
        globalPtr, llvm::ArrayRef<mlir::LLVM::GEPArg>{0, 0});
  }

  void createConstantFunc(
      mlir::OpBuilder &builder, mlir::Location loc, llvm::StringRef name,
      mlir::Type returnType,
      llvm::function_ref<mlir::Value(mlir::OpBuilder &, mlir::Location)>
          valueConstructor) const {
    mlir::OpBuilder::InsertionGuard guard(builder);

    mlir::FunctionType funcType = builder.getFunctionType({}, returnType);
    mlir::func::FuncOp funcOp =
        builder.create<mlir::func::FuncOp>(loc, name, funcType);
    mlir::Block *entryBlock = funcOp.addEntryBlock();
    builder.setInsertionPointToEnd(entryBlock);

    mlir::Value value = valueConstructor(builder, loc);
    builder.create<mlir::func::ReturnOp>(loc, value);
  }
};
} // namespace

namespace {

class InstantiationTokenOpLowering : public FMI3OpRewritePattern<InstantiationTokenOp> {
public:
  using FMI3OpRewritePattern<InstantiationTokenOp>::FMI3OpRewritePattern;

  mlir::LogicalResult
  matchAndRewrite(InstantiationTokenOp op,
                  mlir::PatternRewriter &rewriter) const override {
    mlir::Location loc = op.getLoc();
    auto moduleOp = op->getParentOfType<mlir::ModuleOp>();

    // char* type.
    mlir::Type opaquePtrType = mlir::LLVM::LLVMPointerType::get(getContext());

    auto funcOp = rewriter.create<mlir::func::FuncOp>(
        loc, "getInstantiationToken", rewriter.getFunctionType({}, opaquePtrType));

    mlir::Block *entryBlock = funcOp.addEntryBlock();
    rewriter.setInsertionPointToStart(entryBlock);

    // Create a global string containing the token.
    mlir::Value result =
        createGlobalString(rewriter, loc, moduleOp, "instantiationToken", op.getInstantiationToken());

    rewriter.create<mlir::func::ReturnOp>(loc, result);

    rewriter.eraseOp(op);
    return mlir::success();
  }
};

template <typename Op>
class GenericTypesOpLoweing : public FMI3OpRewritePattern<Op> {

protected:
  virtual std::string getFuncName() const = 0;
  mlir::LogicalResult createGettersRuntime(mlir::PatternRewriter &rewriter, mlir::Location loc, mlir::ArrayAttr varAttrs) const {
    
    // Ptr to the index
    mlir::Type ptrType =
        mlir::LLVM::LLVMPointerType::get(rewriter.getContext());
    
    llvm::SmallVector<mlir::Type, 2> argTypes;
    argTypes.push_back(rewriter.getI64Type());
    argTypes.push_back(ptrType);

    auto getfuncOp = rewriter.create<mlir::func::FuncOp>(
        loc, "get"+getFuncName(),
        rewriter.getFunctionType(argTypes, rewriter.getF64Type()));

    // Create the entry block.
    mlir::Block *entryBlock = getfuncOp.addEntryBlock();
    
    // Create the last block receiving the value to be returned.
    mlir::Block *returnBlock = rewriter.createBlock(
        &getfuncOp.getFunctionBody(), getfuncOp.getFunctionBody().end(),
        rewriter.getF64Type(), loc);
    
    rewriter.setInsertionPointToEnd(returnBlock);

    rewriter.create<mlir::func::ReturnOp>(loc, returnBlock->getArgument(0));
    
    // Create the blocks and the switch.
    size_t numCases = varAttrs.size();
    llvm::SmallVector<int64_t> caseValues(numCases);
    llvm::SmallVector<mlir::Block *> caseBlocks(numCases);
    llvm::SmallVector<mlir::ValueRange> caseOperandsRefs(numCases);

    for(size_t i = 0; i < numCases; ++i){
      caseValues[i] = mlir::dyn_cast<mlir::IntegerAttr>(varAttrs[i]).getInt();
      caseBlocks[i] = rewriter.createBlock(returnBlock);
      caseOperandsRefs[i] = {};
    }

    rewriter.setInsertionPointToStart(entryBlock);
    mlir::Value defaultOperand = rewriter.create<mlir::arith::ConstantOp>(
        loc, rewriter.getF64FloatAttr(-1));

    rewriter.create<mlir::cf::SwitchOp>(
        loc, entryBlock->getArgument(0), returnBlock, defaultOperand,
        rewriter.getI64TensorAttr(caseValues), caseBlocks, caseOperandsRefs);

    rewriter.setInsertionPointToStart(entryBlock);

    // Populate the case blocks.
    for (auto vr : llvm::enumerate(
             varAttrs.getAsRange<mlir::IntegerAttr>())) {
      size_t i = vr.index();
      rewriter.setInsertionPointToStart(caseBlocks[i]);
      std::string getterName = "var_getter_"+std::to_string(vr.value().getInt()-1);
      mlir::func::CallOp callOp;
      callOp = rewriter.create<mlir::func::CallOp>(
          loc, getterName, rewriter.getF64Type(),
          getfuncOp.getArgument(1));
      rewriter.create<mlir::cf::BranchOp>(loc, returnBlock,
                                          callOp.getResult(0));
    }
    rewriter.setInsertionPointAfter(getfuncOp);
    return mlir::success();
  }
  
  mlir::LogicalResult 
  createGetterSetters(std::string funcType, std::string funcName, mlir::PatternRewriter &rewriter, mlir::Location loc, mlir::ArrayAttr varAttrs, mlir::ArrayAttr dimAttrs, mlir::Type type)const {
    llvm::SmallVector<mlir::Type, 2> argTypes;
    argTypes.push_back(rewriter.getI64Type());
    argTypes.push_back(mlir::MemRefType::get({mlir::ShapedType::kDynamic}, type));
    
    auto funcOp = rewriter.create<mlir::func::FuncOp>(
        loc, funcType+getFuncName()+"Value",
        rewriter.getFunctionType(argTypes, rewriter.getI1Type()));

    // Create the entry block.
    mlir::Block *entryBlock = funcOp.addEntryBlock();
    
    // Create the last block receiving the value to be returned.
    mlir::Block *returnBlock = rewriter.createBlock(
        &funcOp.getFunctionBody(), funcOp.getFunctionBody().end(), rewriter.getI1Type(), loc);

    rewriter.setInsertionPointToEnd(returnBlock);

    rewriter.create<mlir::func::ReturnOp>(loc, returnBlock->getArgument(0));

    // Create the blocks and the switch.
    size_t numCases = varAttrs.size();
    llvm::SmallVector<int64_t> caseValues(numCases);
    llvm::SmallVector<mlir::Block *> caseBlocks(numCases);
    llvm::SmallVector<mlir::ValueRange> caseOperandsRefs(numCases);

    for(size_t i = 0; i < numCases; ++i){
      caseValues[i] = mlir::dyn_cast<mlir::IntegerAttr>(varAttrs[i]).getInt();
      caseBlocks[i] = rewriter.createBlock(returnBlock);
      caseOperandsRefs[i] = {};
    }

    rewriter.setInsertionPointToStart(entryBlock);
    mlir::Value defaultOperand = rewriter.create<mlir::arith::ConstantOp>(
        loc, rewriter.getBoolAttr(false));
    rewriter.create<mlir::cf::SwitchOp>(
        loc, entryBlock->getArgument(0), returnBlock, defaultOperand,
        rewriter.getI64TensorAttr(caseValues), caseBlocks, caseOperandsRefs);
    
    rewriter.setInsertionPointToStart(entryBlock);
    // Populate the case blocks.
    for (auto vr : llvm::enumerate(
             varAttrs.getAsRange<mlir::IntegerAttr>())) {
      size_t i = vr.index();
      rewriter.setInsertionPointToStart(caseBlocks[i]);
      
      std::string name = funcName+std::to_string(vr.value().getInt());
      // mlir::FlatSymbolRefAttr funcName = mlir::FlatSymbolRefAttr::get(rewriter.getContext(), name);
      mlir::ArrayAttr dim = mlir::dyn_cast<mlir::ArrayAttr>(dimAttrs[i]);
      llvm::SmallVector<int64_t> shape;
      int64_t size = 1;
      for(auto d : dim.getAsRange<mlir::IntegerAttr>()){
        shape.push_back(d.getInt());
        size*=d.getInt();
      }
      llvm::SmallVector<int64_t, 1> sizeArr;
      sizeArr.push_back(size);
      mlir::Type inputType = mlir::MemRefType::get(sizeArr, type);
      mlir::Value newValue = rewriter.create<mlir::memref::CastOp>(
        loc, inputType, funcOp.getArgument(1));
      if(shape.size()>1){
        mlir::MemRefType memRefType = mlir::MemRefType::get(shape, type);
        mlir::ReassociationIndices reassociation;
        for(size_t i=0; i<shape.size(); i++){
          reassociation.push_back(i);
        }
        llvm::SmallVector<mlir::ReassociationIndices> reassociationList = {reassociation};
        newValue = rewriter.create<mlir::memref::ExpandShapeOp>(
          loc, memRefType, newValue, reassociationList);
      }else if(shape.empty()){
        mlir::MemRefType memRefType = mlir::MemRefType::get(shape, type);
        llvm::SmallVector<mlir::ReassociationIndices> reassociationList = {};
        newValue = rewriter.create<mlir::memref::CollapseShapeOp>(
          loc, memRefType, newValue, reassociationList);
      }

      mlir::func::CallOp callOp;
      callOp = rewriter.create<mlir::func::CallOp>(
          loc, name, rewriter.getI1Type(), newValue);
      rewriter.create<mlir::cf::BranchOp>(loc, returnBlock, callOp.getResult(0));
    }
    rewriter.setInsertionPointAfter(funcOp);

    return mlir::success();
  }

  mlir::LogicalResult createGetters(mlir::PatternRewriter &rewriter, mlir::Location loc, mlir::ArrayAttr varAttrs, mlir::ArrayAttr dimAttrs, mlir::Type type)const {
    return createGetterSetters("get", "fmi3_getter_", rewriter, loc, varAttrs, dimAttrs, type);
    // llvm::SmallVector<mlir::Type, 3> argTypes_set;
    // argTypes_set.push_back(rewriter.getI64Type());
    // argTypes_set.push_back(mlir::MemRefType::get({mlir::ShapedType::kDynamic}, getFuncType(rewriter)));
    
    // auto setfuncOp = rewriter.create<mlir::func::FuncOp>(
    //     loc, "get"+getFuncName(),
    //     rewriter.getFunctionType(argTypes_set, {}));

    // // Create the entry block.
    // mlir::Block *entryBlock_set = setfuncOp.addEntryBlock();
    
    // // Create the last block receiving the value to be returned.
    // mlir::Block *returnBlock_set = rewriter.createBlock(
    //     &setfuncOp.getFunctionBody(), setfuncOp.getFunctionBody().end());

    // rewriter.setInsertionPointToEnd(returnBlock_set);

    // rewriter.create<mlir::func::ReturnOp>(loc);

    // // Create the blocks and the switch.
    // size_t numCases = varAttrs.size();
    // llvm::SmallVector<int64_t> caseValues(numCases);
    // llvm::SmallVector<mlir::Block *> caseBlocks(numCases);
    // llvm::SmallVector<mlir::ValueRange> caseOperandsRefs(numCases);

    // for(size_t i = 0; i < numCases; ++i){
    //   caseValues[i] = mlir::dyn_cast<mlir::IntegerAttr>(varAttrs[i]).getInt();
    //   caseBlocks[i] = rewriter.createBlock(returnBlock_set);
    //   caseOperandsRefs[i] = {};
    // }

    // rewriter.setInsertionPointToStart(entryBlock_set);
    // rewriter.create<mlir::cf::SwitchOp>(
    //     loc, entryBlock_set->getArgument(0), returnBlock_set, mlir::ValueRange{},
    //     rewriter.getI64TensorAttr(caseValues), caseBlocks, caseOperandsRefs);

    
    // //rewriter.setInsertionPointToStart(entryBlock_set);
    // // Populate the case blocks.
    // for (auto vr : llvm::enumerate(
    //          varAttrs.getAsRange<mlir::IntegerAttr>())) {
    //   size_t i = vr.index();
    //   rewriter.setInsertionPointToStart(caseBlocks[i]);
    //   std::string name = "new_var_getter_"+std::to_string(vr.value().getInt()-1);
    //   mlir::FlatSymbolRefAttr setterName = mlir::FlatSymbolRefAttr::get(rewriter.getContext(), name);
    //   mlir::ArrayAttr dim = mlir::dyn_cast<mlir::ArrayAttr>(dimAttrs[i]);
    //   llvm::SmallVector<int64_t> shape;
    //   int64_t size = 1;
    //   for(auto d : dim.getAsRange<mlir::IntegerAttr>()){
    //     shape.push_back(d.getInt());
    //     size*=d.getInt();
    //   }
    //   llvm::SmallVector<int64_t, 1> sizeArr;
    //   sizeArr.push_back(size);
    //   mlir::Type inputType = mlir::MemRefType::get(sizeArr, getFuncType(rewriter));
    //   mlir::Value newValue = rewriter.create<mlir::memref::CastOp>(
    //     loc, inputType, setfuncOp.getArgument(1));
    //   if(shape.size()>1){
    //     mlir::MemRefType memRefType = mlir::MemRefType::get(shape, getFuncType(rewriter));
    //     mlir::ReassociationIndices reassociation;
    //     for(size_t i=0; i<shape.size(); i++){
    //       reassociation.push_back(i);
    //     }
    //     llvm::SmallVector<mlir::ReassociationIndices> reassociationList = {reassociation};
    //     newValue = rewriter.create<mlir::memref::ExpandShapeOp>(
    //       loc, memRefType, newValue, reassociationList);
    //   }else if(shape.empty()){
    //     mlir::MemRefType memRefType = mlir::MemRefType::get(shape, getFuncType(rewriter));
    //     llvm::SmallVector<mlir::ReassociationIndices> reassociationList = {};
    //     newValue = rewriter.create<mlir::memref::CollapseShapeOp>(
    //       loc, memRefType, newValue, reassociationList);
    //   }

    //   mlir::func::CallOp callOp;
    //   callOp = rewriter.create<mlir::func::CallOp>(
    //       loc, setterName.getValue(), mlir::TypeRange(), newValue);
    //   rewriter.create<mlir::cf::BranchOp>(loc, returnBlock_set);
    // }
    // rewriter.setInsertionPointAfter(setfuncOp);

    // return mlir::success();
  }
  mlir::LogicalResult createSetters(mlir::PatternRewriter &rewriter, mlir::Location loc, mlir::ArrayAttr varAttrs, mlir::ArrayAttr dimAttrs, mlir::Type type)const {
    
    return createGetterSetters("set", "fmi3_setter_", rewriter, loc, varAttrs, dimAttrs, type);
    

    // TENSOR TYPE
    // llvm::SmallVector<mlir::Type, 2> argTypes;
    // argTypes.push_back(rewriter.getI64Type());
    // argTypes.push_back(mlir::RankedTensorType::get({mlir::ShapedType::kDynamic}, type));
    
    // auto funcOp = rewriter.create<mlir::func::FuncOp>(
    //     loc, "set"+getFuncName()+"Value",
    //     rewriter.getFunctionType(argTypes, rewriter.getI1Type()));

    // // Create the entry block.
    // mlir::Block *entryBlock = funcOp.addEntryBlock();
    
    // // Create the last block receiving the value to be returned.
    // mlir::Block *returnBlock = rewriter.createBlock(
    //     &funcOp.getFunctionBody(), funcOp.getFunctionBody().end(), rewriter.getI1Type(), loc);

    // rewriter.setInsertionPointToEnd(returnBlock);

    // rewriter.create<mlir::func::ReturnOp>(loc, returnBlock->getArgument(0));

    // // Create the blocks and the switch.
    // size_t numCases = varAttrs.size();
    // llvm::SmallVector<int64_t> caseValues(numCases);
    // llvm::SmallVector<mlir::Block *> caseBlocks(numCases);
    // llvm::SmallVector<mlir::ValueRange> caseOperandsRefs(numCases);

    // for(size_t i = 0; i < numCases; ++i){
    //   caseValues[i] = mlir::dyn_cast<mlir::IntegerAttr>(varAttrs[i]).getInt();
    //   caseBlocks[i] = rewriter.createBlock(returnBlock);
    //   caseOperandsRefs[i] = {};
    // }

    // rewriter.setInsertionPointToStart(entryBlock);
    // mlir::Value defaultOperand = rewriter.create<mlir::arith::ConstantOp>(
    //     loc, rewriter.getBoolAttr(false));
    // rewriter.create<mlir::cf::SwitchOp>(
    //     loc, entryBlock->getArgument(0), returnBlock, defaultOperand,
    //     rewriter.getI64TensorAttr(caseValues), caseBlocks, caseOperandsRefs);
    
    // rewriter.setInsertionPointToStart(entryBlock);
    // // Populate the case blocks.
    // for (auto vr : llvm::enumerate(
    //          varAttrs.getAsRange<mlir::IntegerAttr>())) {
    //   size_t i = vr.index();
    //   rewriter.setInsertionPointToStart(caseBlocks[i]);
      
    //   std::string name = "fmi3_setter_"+std::to_string(vr.value().getInt());
    //   // mlir::FlatSymbolRefAttr funcName = mlir::FlatSymbolRefAttr::get(rewriter.getContext(), name);
    //   mlir::ArrayAttr dim = mlir::dyn_cast<mlir::ArrayAttr>(dimAttrs[i]);
    //   llvm::SmallVector<int64_t> shape;
    //   int64_t size = 1;
    //   for(auto d : dim.getAsRange<mlir::IntegerAttr>()){
    //     shape.push_back(d.getInt());
    //     size*=d.getInt();
    //   }
    //   llvm::SmallVector<int64_t, 1> sizeArr;
    //   sizeArr.push_back(size);
    //   mlir::Type inputType = mlir::RankedTensorType::get(sizeArr, type);
    //   mlir::Value newValue = rewriter.create<mlir::tensor::CastOp>(
    //     loc, inputType, funcOp.getArgument(1));
    //   if(shape.size()>1){
    //     mlir::RankedTensorType tensorType = mlir::RankedTensorType::get(shape, type);
    //     mlir::ReassociationIndices reassociation;
    //     for(size_t i=0; i<shape.size(); i++){
    //       reassociation.push_back(i);
    //     }
    //     llvm::SmallVector<mlir::ReassociationIndices> reassociationList = {reassociation};
    //     newValue = rewriter.create<mlir::tensor::ExpandShapeOp>(
    //       loc, tensorType, newValue, reassociationList);
    //   }else if(shape.empty()){
    //     mlir::RankedTensorType tensorType = mlir::RankedTensorType::get(shape, type);
    //     llvm::SmallVector<mlir::ReassociationIndices> reassociationList = {};
    //     newValue = rewriter.create<mlir::tensor::CollapseShapeOp>(
    //       loc, tensorType, newValue, reassociationList);
    //   }

    //   mlir::func::CallOp callOp;
    //   callOp = rewriter.create<mlir::func::CallOp>(
    //       loc, name, rewriter.getI1Type(), newValue);
    //   rewriter.create<mlir::cf::BranchOp>(loc, returnBlock, callOp.getResult(0));
    // }
    // rewriter.setInsertionPointAfter(funcOp);

    // return mlir::success();
  }
  
  mlir::LogicalResult createGetTotalNumVariables(mlir::PatternRewriter &rewriter, mlir::Location loc, mlir::ArrayAttr varAttrs, mlir::ArrayAttr dimAttrs)const {
    auto funcOp = rewriter.create<mlir::func::FuncOp>(
        loc, "getTotalNumVariablesOf"+getFuncName(),
        rewriter.getFunctionType(mlir::ValueRange{}, rewriter.getI64Type()));
    mlir::Block *entryBlock = funcOp.addEntryBlock();
    rewriter.setInsertionPointToStart(entryBlock);
    mlir::Value result = rewriter.create<mlir::arith::ConstantOp>(
        loc, rewriter.getI64IntegerAttr(varAttrs.size()));
    rewriter.create<mlir::func::ReturnOp>(loc, result);
    rewriter.setInsertionPointAfter(funcOp);
    return mlir::success();
  }
  
  mlir::LogicalResult createGetTotalNumValues(mlir::PatternRewriter &rewriter, mlir::Location loc, mlir::ArrayAttr varAttrs, mlir::ArrayAttr dimAttrs)const {
    auto funcOp = rewriter.create<mlir::func::FuncOp>(
        loc, "getTotalNumValuesOf"+getFuncName(),
        rewriter.getFunctionType(mlir::ValueRange{}, rewriter.getI64Type()));
    mlir::Block *entryBlock = funcOp.addEntryBlock();
    rewriter.setInsertionPointToStart(entryBlock);
    size_t tot_size = 0;
    for (auto dim : llvm::enumerate(
             dimAttrs.getAsRange<mlir::ArrayAttr>())) {
      size_t size = 1;
      for(auto d : dim.value().getAsRange<mlir::IntegerAttr>()){
        size*=d.getInt();
      }
      tot_size += size;
    }
    mlir::Value result = rewriter.create<mlir::arith::ConstantOp>(
        loc, rewriter.getI64IntegerAttr(tot_size));
    rewriter.create<mlir::func::ReturnOp>(loc, result);
    rewriter.setInsertionPointAfter(funcOp);
    return mlir::success();
  }

  mlir::LogicalResult createIsType(mlir::PatternRewriter &rewriter, mlir::Location loc, mlir::ArrayAttr varAttrs)const {
    auto funcOp = rewriter.create<mlir::func::FuncOp>(
        loc, "is"+getFuncName(),
        rewriter.getFunctionType(rewriter.getI64Type(), rewriter.getI1Type()));

    // Create the entry block.
    mlir::Block *entryBlock = funcOp.addEntryBlock();
    
    // Create the last block receiving the value to be returned.
    mlir::Block *returnBlock = rewriter.createBlock(
        &funcOp.getFunctionBody(), funcOp.getFunctionBody().end(), rewriter.getI1Type(), loc);

    rewriter.setInsertionPointToEnd(returnBlock);

    rewriter.create<mlir::func::ReturnOp>(loc, returnBlock->getArgument(0));

    // Create the blocks and the switch.
    size_t numCases = varAttrs.size();
    llvm::SmallVector<int64_t> caseValues(numCases);
    llvm::SmallVector<mlir::Block *> caseBlocks(numCases);
    llvm::SmallVector<mlir::ValueRange> caseOperandsRefs(numCases);

    for(size_t i = 0; i < numCases; ++i){
      caseValues[i] = mlir::dyn_cast<mlir::IntegerAttr>(varAttrs[i]).getInt();;
      caseBlocks[i] = rewriter.createBlock(returnBlock);
      caseOperandsRefs[i] = {};
    }

    rewriter.setInsertionPointToStart(entryBlock);
    mlir::Value defaultOperand = rewriter.create<mlir::arith::ConstantOp>(
        loc, rewriter.getBoolAttr(false));
    rewriter.create<mlir::cf::SwitchOp>(
        loc, entryBlock->getArgument(0), returnBlock, defaultOperand,
        rewriter.getI64TensorAttr(caseValues), caseBlocks, caseOperandsRefs);
    
    rewriter.setInsertionPointToStart(entryBlock);
    // result value
    mlir::Value result = rewriter.create<mlir::arith::ConstantOp>(
      loc, rewriter.getBoolAttr(true));

    // Populate the case blocks.
    for (auto vr : llvm::enumerate(
             varAttrs.getAsRange<mlir::IntegerAttr>())) {
      size_t i = vr.index();
      rewriter.setInsertionPointToStart(caseBlocks[i]);
      rewriter.create<mlir::cf::BranchOp>(loc, returnBlock, result);
    }
    rewriter.setInsertionPointAfter(funcOp);

    return mlir::success();
  }
public:
  using FMI3OpRewritePattern<Op>::FMI3OpRewritePattern;
  mlir::LogicalResult
  matchAndRewrite(Op op,
                  mlir::PatternRewriter &rewriter) const override {
    mlir::Location loc = op.getLoc();

    if (mlir::failed(createGetters(rewriter, loc, op.getVrs(), op.getDim(), op.getType()))) {
      return mlir::failure();
    }
    if (mlir::failed(createSetters(rewriter, loc, op.getVrs(), op.getDim(), op.getType()))) {
      return mlir::failure();
    }
    if (mlir::failed(createGetTotalNumVariables(rewriter, loc, op.getVrs(), op.getDim()))) {
      return mlir::failure();
    }
    if (mlir::failed(createGetTotalNumValues(rewriter, loc, op.getVrs(), op.getDim()))) {
      return mlir::failure();
    }
    if (mlir::failed(createIsType(rewriter, loc, op.getVrs()))) {
      return mlir::failure();
    }
    rewriter.eraseOp(op);
    return mlir::success();
  }
};

class FloatVarsOpLowering : public GenericTypesOpLoweing<FloatVarsOp> {
public:
  using GenericTypesOpLoweing<FloatVarsOp>::GenericTypesOpLoweing;
protected:
  std::string getFuncName() const override {return "FloatVariable";}
};

class IntVarsOpLowering : public GenericTypesOpLoweing<IntVarsOp> {
public:
  using GenericTypesOpLoweing<IntVarsOp>::GenericTypesOpLoweing;
protected:
  std::string getFuncName() const override {return "IntegerVariable";}
};

class BoolVarsOpLowering : public GenericTypesOpLoweing<BoolVarsOp> {
public:
  using GenericTypesOpLoweing<BoolVarsOp>::GenericTypesOpLoweing;
protected:
  std::string getFuncName() const override {return "BooleanVariable";}
};

class VariableSizesOpLowering : public FMI3OpRewritePattern<VariableSizesOp> {
public:
  using FMI3OpRewritePattern<VariableSizesOp>::FMI3OpRewritePattern;
  
  mlir::LogicalResult
  matchAndRewrite(VariableSizesOp op, mlir::PatternRewriter &rewriter) const override {
    mlir::Location loc = op.getLoc();
    
    auto funcOp = rewriter.create<mlir::func::FuncOp>(
        loc, "getVariableSize",
        rewriter.getFunctionType(rewriter.getI64Type(), rewriter.getI64Type()));

    // Create the entry block.
    mlir::Block *entryBlock = funcOp.addEntryBlock();
    
    // Create the last block receiving the value to be returned.
    mlir::Block *returnBlock = rewriter.createBlock(
        &funcOp.getFunctionBody(), funcOp.getFunctionBody().end(), rewriter.getI64Type(), loc);

    rewriter.setInsertionPointToEnd(returnBlock);

    rewriter.create<mlir::func::ReturnOp>(loc, returnBlock->getArgument(0));

    // Create the blocks and the switch.
    size_t numCases = op.getSizes().size();
    llvm::SmallVector<int64_t> caseValues(numCases);
    llvm::SmallVector<mlir::Block *> caseBlocks(numCases);
    llvm::SmallVector<mlir::ValueRange> caseOperandsRefs(numCases);

    for(size_t i = 0; i < numCases; ++i){
      caseValues[i] = i+1;
      caseBlocks[i] = rewriter.createBlock(returnBlock);
      caseOperandsRefs[i] = {};
    }

    rewriter.setInsertionPointToStart(entryBlock);
    mlir::Value defaultOperand = rewriter.create<mlir::arith::ConstantOp>(
        loc, rewriter.getI64IntegerAttr(0));
    rewriter.create<mlir::cf::SwitchOp>(
        loc, entryBlock->getArgument(0), returnBlock, defaultOperand,
        rewriter.getI64TensorAttr(caseValues), caseBlocks, caseOperandsRefs);
    
    rewriter.setInsertionPointToStart(entryBlock);
    // Populate the case blocks.
    for (auto size : llvm::enumerate(
             op.getSizes().getAsRange<mlir::IntegerAttr>())) {
      size_t i = size.index();
      rewriter.setInsertionPointToStart(caseBlocks[i]);
      mlir::Value result = rewriter.create<mlir::arith::ConstantOp>(
        loc, size.value());
      rewriter.create<mlir::cf::BranchOp>(loc, returnBlock, result);
    }
    rewriter.setInsertionPointAfter(funcOp);

    rewriter.eraseOp(op);
    return mlir::success();
  }
};

class RealBitWidthOpLowering : public FMI3OpRewritePattern<RealBitWidthOp> {
public:
  using FMI3OpRewritePattern<RealBitWidthOp>::FMI3OpRewritePattern;
  
  mlir::LogicalResult
  matchAndRewrite(RealBitWidthOp op, mlir::PatternRewriter &rewriter) const override {
    mlir::Location loc = op.getLoc();
    
    auto funcOp = rewriter.create<mlir::func::FuncOp>(
        loc, "getRealBitWidth",
        rewriter.getFunctionType(mlir::ValueRange{}, rewriter.getI64Type()));
    mlir::Block *entryBlock = funcOp.addEntryBlock();
    rewriter.setInsertionPointToStart(entryBlock);
    mlir::Value result = rewriter.create<mlir::arith::ConstantOp>(
        loc, rewriter.getI64IntegerAttr(op.getBitwidth()));
    rewriter.create<mlir::func::ReturnOp>(loc, result);
    rewriter.setInsertionPointAfter(funcOp);

    
    rewriter.eraseOp(op);
    return mlir::success();
  }
};

class IntegerBitWidthOpLowering : public FMI3OpRewritePattern<IntegerBitWidthOp> {
public:
  using FMI3OpRewritePattern<IntegerBitWidthOp>::FMI3OpRewritePattern;
  
  mlir::LogicalResult
  matchAndRewrite(IntegerBitWidthOp op, mlir::PatternRewriter &rewriter) const override {
    mlir::Location loc = op.getLoc();
    
    auto funcOp = rewriter.create<mlir::func::FuncOp>(
        loc, "getIntegerBitWidth",
        rewriter.getFunctionType(mlir::ValueRange{}, rewriter.getI64Type()));
    mlir::Block *entryBlock = funcOp.addEntryBlock();
    rewriter.setInsertionPointToStart(entryBlock);
    mlir::Value result = rewriter.create<mlir::arith::ConstantOp>(
        loc, rewriter.getI64IntegerAttr(op.getBitwidth()));
    rewriter.create<mlir::func::ReturnOp>(loc, result);
    rewriter.setInsertionPointAfter(funcOp);

    rewriter.eraseOp(op);
    return mlir::success();
  }
};

class VariableOpLowering : public FMI3OpRewritePattern<VariableOp> {
public:
  using FMI3OpRewritePattern<VariableOp>::FMI3OpRewritePattern;
protected:
  mlir::LogicalResult createGetterFunc(VariableOp &op,
                  mlir::PatternRewriter &rewriter, mlir::Location loc, llvm::StringRef globalVarName, mlir::MemRefType variableMemRefType) const {
    auto funcOp = rewriter.create<mlir::fmi3::VariableGetterOp>(
        loc, "fmi3_getter_"+std::to_string(op.getValueReference()),
        rewriter.getFunctionType(variableMemRefType, rewriter.getI1Type()));
    
    mlir::Block *entryBlock = funcOp.addEntryBlock();
    rewriter.setInsertionPointToStart(entryBlock);
    auto readOp = rewriter.create<mlir::fmi3::CopyFromOp>(loc, rewriter.getI1Type(),
         globalVarName, entryBlock->getArgument(0), variableMemRefType);
    rewriter.create<mlir::fmi3::ReturnOp>(loc, readOp.getResult());
    rewriter.setInsertionPointAfter(funcOp);
    return mlir::success();
  }
  mlir::LogicalResult createSetterFunc(VariableOp &op,
                  mlir::PatternRewriter &rewriter, mlir::Location loc, llvm::StringRef globalVarName, mlir::MemRefType variableMemRefType) const {
    auto funcOp = rewriter.create<mlir::fmi3::VariableSetterOp>(
        loc, "fmi3_setter_"+std::to_string(op.getValueReference()),
        rewriter.getFunctionType(variableMemRefType, rewriter.getI1Type()));
    
    mlir::Block *entryBlock = funcOp.addEntryBlock();
    rewriter.setInsertionPointToStart(entryBlock);
    auto writeOp = rewriter.create<mlir::fmi3::CopyInOp>(loc, rewriter.getI1Type(),
         entryBlock->getArgument(0), globalVarName, variableMemRefType);
    if(op.getVariability() == mlir::fmi3::Variability::Constant){
      writeOp.setIsConstant(true);
    }else if (op.getCausality()== mlir::fmi3::Causality::CalculatedParameter){
      writeOp.setIsCalculated(true);
    }
    rewriter.create<mlir::fmi3::ReturnOp>(loc, writeOp.getResult());
    rewriter.setInsertionPointAfter(funcOp);
    return mlir::success();
  }
public:
  mlir::LogicalResult
  matchAndRewrite(VariableOp op,
                  mlir::PatternRewriter &rewriter) const override {
    if(op.getValueReference()==0){
      rewriter.eraseOp(op);
      return mlir::success();
    }

    // llvm::SmallVector<int64_t> shape;
    // for(auto dim : op.getDimensions().getAsRange<mlir::IntegerAttr>()){
    //   shape.push_back(dim.getInt());
    // }
    // mlir::MemRefType variableMemRefType = mlir::MemRefType::get(shape, op.getType());

    auto moduleOp = op->getParentOfType<mlir::ModuleOp>();
    llvm::StringRef globalVarName; 
    mlir::MemRefType variableMemRefType;
    for(auto globalOp : moduleOp.getOps<mlir::memref::GlobalOp>()){
      if (mlir::Attribute attr = globalOp->getAttr("fmi3_var_name")) {
        auto strAttr = mlir::dyn_cast<mlir::StringAttr>(attr);
        if(strAttr.getValue() == op.getName()){
          globalVarName = globalOp.getSymName();
          variableMemRefType = globalOp.getType();
        }
      }
    }
    
    if (mlir::failed(createGetterFunc(op, rewriter, op.getLoc(), globalVarName, variableMemRefType))) {
      return mlir::failure();
    }
    if (mlir::failed(createSetterFunc(op, rewriter, op.getLoc(), globalVarName, variableMemRefType))) {
      return mlir::failure();
    }

    rewriter.eraseOp(op);
    return mlir::success();
  }
};

class StartsOpLowering : public FMI3OpRewritePattern<StartsOp> {
public:
  using FMI3OpRewritePattern<StartsOp>::FMI3OpRewritePattern;
  
  mlir::LogicalResult
  matchAndRewrite(StartsOp op, mlir::PatternRewriter &rewriter) const override {
    auto loc = op.getLoc();
    auto funcOp = rewriter.create<mlir::func::FuncOp>(
        loc, "hasStart",
        rewriter.getFunctionType(rewriter.getI64Type(), rewriter.getI1Type()));

    // Create the entry block.
    mlir::Block *entryBlock = funcOp.addEntryBlock();
    
    // Create the last block receiving the value to be returned.
    mlir::Block *returnBlock = rewriter.createBlock(
        &funcOp.getFunctionBody(), funcOp.getFunctionBody().end(), rewriter.getI1Type(), loc);

    rewriter.setInsertionPointToEnd(returnBlock);

    rewriter.create<mlir::func::ReturnOp>(loc, returnBlock->getArgument(0));

    auto varAttrs = op.getValueReferences();
    // Create the blocks and the switch.
    size_t numCases = varAttrs.size();
    llvm::SmallVector<int64_t> caseValues(numCases);
    llvm::SmallVector<mlir::Block *> caseBlocks(numCases);
    llvm::SmallVector<mlir::ValueRange> caseOperandsRefs(numCases);

    for(size_t i = 0; i < numCases; ++i){
      caseValues[i] = mlir::dyn_cast<mlir::IntegerAttr>(varAttrs[i]).getInt();;
      caseBlocks[i] = rewriter.createBlock(returnBlock);
      caseOperandsRefs[i] = {};
    }

    rewriter.setInsertionPointToStart(entryBlock);
    mlir::Value defaultOperand = rewriter.create<mlir::arith::ConstantOp>(
        loc, rewriter.getBoolAttr(false));
    rewriter.create<mlir::cf::SwitchOp>(
        loc, entryBlock->getArgument(0), returnBlock, defaultOperand,
        rewriter.getI64TensorAttr(caseValues), caseBlocks, caseOperandsRefs);
    
    rewriter.setInsertionPointToStart(entryBlock);
    // result value
    mlir::Value result = rewriter.create<mlir::arith::ConstantOp>(
        loc, rewriter.getBoolAttr(true));

    // Populate the case blocks.
    for (auto vr : llvm::enumerate(
             varAttrs.getAsRange<mlir::IntegerAttr>())) {
      size_t i = vr.index();
      rewriter.setInsertionPointToStart(caseBlocks[i]);
      rewriter.create<mlir::cf::BranchOp>(loc, returnBlock, result);
    }
    rewriter.setInsertionPointAfter(funcOp);

    rewriter.eraseOp(op);
    return mlir::success();
  }
};


class VariableSetterOpLowering : public FMI3OpRewritePattern<VariableSetterOp> {
public:
  using FMI3OpRewritePattern<VariableSetterOp>::FMI3OpRewritePattern;

  mlir::LogicalResult
  matchAndRewrite(VariableSetterOp op,
                  mlir::PatternRewriter &rewriter) const override {

    auto funcOp = rewriter.create<mlir::func::FuncOp>(
        op.getLoc(), op.getSymName(), op.getFunctionType());

    rewriter.inlineRegionBefore(op.getBodyRegion(), funcOp.getFunctionBody(),
                                funcOp.getFunctionBody().end());
    rewriter.eraseOp(op);
    return mlir::success();
  }
};

class VariableGetterOpLowering : public FMI3OpRewritePattern<VariableGetterOp> {
public:
  using FMI3OpRewritePattern<VariableGetterOp>::FMI3OpRewritePattern;

  mlir::LogicalResult
  matchAndRewrite(VariableGetterOp op,
                  mlir::PatternRewriter &rewriter) const override {

    auto funcOp = rewriter.create<mlir::func::FuncOp>(
        op.getLoc(), op.getSymName(), op.getFunctionType());

    rewriter.inlineRegionBefore(op.getBodyRegion(), funcOp.getFunctionBody(),
                                funcOp.getFunctionBody().end());
    rewriter.eraseOp(op);
    return mlir::success();
  }
};

class CopyInOpLowering : public FMI3OpRewritePattern<CopyInOp> {
public:
  using FMI3OpRewritePattern<CopyInOp>::FMI3OpRewritePattern;

  mlir::LogicalResult
  matchAndRewrite(CopyInOp op,
                  mlir::PatternRewriter &rewriter) const override {

    auto loc = op.getLoc();

    // TODO: get memRef reference using varName without computing from the vr?
    // std::string varName = op.getDest()==1? "var" : "var_"+std::to_string(op.getDest()-2);

    
   

    mlir::Value result;
    if(op.getIsConstant() 
    // TODO: CalculatedParameters should not have a setter
    // || op.getIsCalculated()
    ){
      result = rewriter.create<mlir::arith::ConstantOp>(
        loc, rewriter.getBoolAttr(false));
    }else{
      // std::string funcName = getGetVariableFuncName(op.getDest());
      // auto callOp = rewriter.create<mlir::func::CallOp>(loc, funcName, op.getVariableType(), mlir::ValueRange());
      
      mlir::Value reference = rewriter.create<mlir::memref::GetGlobalOp>(
        op.getLoc(), op.getVariableType(), op.getDest());
      rewriter.create<mlir::memref::CopyOp>(loc, op.getSource(), reference);//callOp.getResult(0));
      result = rewriter.create<mlir::arith::ConstantOp>(
        loc, rewriter.getBoolAttr(true));
    }
    
    rewriter.replaceOp(op, result);
    return mlir::success();
  }
};

class CopyFromOpLowering : public FMI3OpRewritePattern<CopyFromOp> {
public:
  using FMI3OpRewritePattern<CopyFromOp>::FMI3OpRewritePattern;

  mlir::LogicalResult
  matchAndRewrite(CopyFromOp op,
                  mlir::PatternRewriter &rewriter) const override {

    auto loc = op.getLoc();

    // TODO: get memRef reference using varName without computing from the vr?
    // std::string varName = op.getSource()==1? "var" : "var_"+std::to_string(op.getSource()-2);

    mlir::Value reference = rewriter.create<mlir::memref::GetGlobalOp>(
        op.getLoc(), op.getVariableType(), op.getSource());
   
    // std::string funcName = getGetVariableFuncName(op.getSource());
    //   auto callOp = rewriter.create<mlir::func::CallOp>(loc, funcName, op.getVariableType(), mlir::ValueRange());
    //   rewriter.create<mlir::memref::CopyOp>(loc, callOp.getResult(0), op.getDest());

    rewriter.create<mlir::memref::CopyOp>(loc, reference, op.getDest());

    mlir::Value result = rewriter.create<mlir::arith::ConstantOp>(
        loc, rewriter.getBoolAttr(true));

    rewriter.replaceOp(op, result);
    return mlir::success();
  }
};

class UpdateICOpLowering : public FMI3OpRewritePattern<UpdateICOp> {
public:
  using FMI3OpRewritePattern<UpdateICOp>::FMI3OpRewritePattern;
  
  mlir::LogicalResult
  matchAndRewrite(UpdateICOp op, mlir::PatternRewriter &rewriter) const override {
    mlir::Location loc = op.getLoc();
    auto inputType = mlir::MemRefType::get({mlir::ShapedType::kDynamic}, rewriter.getI1Type());
    auto funcOp = rewriter.create<mlir::func::FuncOp>(
        loc, "updateVariables",
        rewriter.getFunctionType(inputType, mlir::TypeRange()));
    
    mlir::Block *entryBlock = funcOp.addEntryBlock();
    rewriter.setInsertionPointToStart(entryBlock);

    op.walk([&](UpdateConditionListOp condOp){
      auto indices = condOp.getDeps();
      auto finalCondition = rewriter.create<UpdateConditionOp>(op.getLoc(), rewriter.getI1Type(), indices, entryBlock->getArgument(0));

      auto ifOp = rewriter.create<mlir::scf::IfOp>(op.getLoc(), finalCondition.getResult(), false);
      mlir::Block *thenBlock = &ifOp.getThenRegion().front();
      mlir::Block *condBlock = &condOp.getRegion().front();
      rewriter.eraseOp(thenBlock->getTerminator());
      rewriter.mergeBlocks(condBlock, thenBlock, {});
      rewriter.setInsertionPointToEnd(thenBlock);
      rewriter.create<mlir::scf::YieldOp>(op.getLoc());
      rewriter.setInsertionPointAfter(ifOp);

      rewriter.eraseOp(condOp);
    });

    rewriter.setInsertionPointToEnd(entryBlock);
    rewriter.create<mlir::func::ReturnOp>(op.getLoc());
    rewriter.eraseOp(op);
    return mlir::success();


  }
};

class UpdateConditionOpLowering : public FMI3OpRewritePattern<UpdateConditionOp> {
public:
  using FMI3OpRewritePattern<UpdateConditionOp>::FMI3OpRewritePattern;
  
  mlir::LogicalResult
  matchAndRewrite(UpdateConditionOp op, mlir::PatternRewriter &rewriter) const override {
    mlir::Value finalCondition;
    for(auto index : op.getDeps().getAsRange<mlir::IntegerAttr>()){
      mlir::Value indexConst = rewriter.create<mlir::arith::ConstantIndexOp>(op.getLoc(), index.getInt());
      mlir::Value cond = rewriter.create<mlir::memref::LoadOp>(op.getLoc(), op.getChanged(), indexConst);
      if(!finalCondition) {
        finalCondition = cond;
      } else {
        finalCondition = rewriter.create<mlir::arith::OrIOp>(op.getLoc(), finalCondition, cond);
      }
    }
    rewriter.replaceOp(op, finalCondition);
    return mlir::success();


  }
};

class InputListOpLowering : public FMI3OpRewritePattern<InputListOp> {
  public:
  using FMI3OpRewritePattern<InputListOp>::FMI3OpRewritePattern;
  
  mlir::LogicalResult
  matchAndRewrite(InputListOp op, mlir::PatternRewriter &rewriter) const override {
    auto loc = op.getLoc();

    auto funcOp = rewriter.create<mlir::func::FuncOp>(
        loc, "isInput",
        rewriter.getFunctionType(rewriter.getI64Type(), rewriter.getI1Type()));

    // Create the entry block.
    mlir::Block *entryBlock = funcOp.addEntryBlock();
    
    // Create the last block receiving the value to be returned.
    mlir::Block *returnBlock = rewriter.createBlock(
        &funcOp.getFunctionBody(), funcOp.getFunctionBody().end(), rewriter.getI1Type(), loc);

    rewriter.setInsertionPointToEnd(returnBlock);

    rewriter.create<mlir::func::ReturnOp>(loc, returnBlock->getArgument(0));

    // Create the blocks and the switch.
    auto inputsAttr = op.getInputs();
    size_t numCases = inputsAttr.size();
    llvm::SmallVector<int64_t> caseValues(numCases);
    llvm::SmallVector<mlir::Block *> caseBlocks(numCases);
    llvm::SmallVector<mlir::ValueRange> caseOperandsRefs(numCases);

    for(size_t i = 0; i < numCases; ++i){
      caseValues[i] = mlir::dyn_cast<mlir::IntegerAttr>(inputsAttr[i]).getInt();;
      caseBlocks[i] = rewriter.createBlock(returnBlock);
      caseOperandsRefs[i] = {};
    }

    rewriter.setInsertionPointToStart(entryBlock);
    mlir::Value defaultOperand = rewriter.create<mlir::arith::ConstantOp>(
        loc, rewriter.getBoolAttr(false));
    rewriter.create<mlir::cf::SwitchOp>(
        loc, entryBlock->getArgument(0), returnBlock, defaultOperand,
        rewriter.getI64TensorAttr(caseValues), caseBlocks, caseOperandsRefs);
    
    rewriter.setInsertionPointToStart(entryBlock);
    // result value
    mlir::Value result = rewriter.create<mlir::arith::ConstantOp>(
      loc, rewriter.getBoolAttr(true));

    // Populate the case blocks.
    for (auto vr : llvm::enumerate(
             inputsAttr.getAsRange<mlir::IntegerAttr>())) {
      size_t i = vr.index();
      rewriter.setInsertionPointToStart(caseBlocks[i]);
      rewriter.create<mlir::cf::BranchOp>(loc, returnBlock, result);
    }
    rewriter.setInsertionPointAfter(funcOp);

    rewriter.eraseOp(op);

    return mlir::success();
  }

};

struct ReturnOpLowering : public FMI3OpRewritePattern<ReturnOp> {
  using FMI3OpRewritePattern<ReturnOp>::FMI3OpRewritePattern;

  mlir::LogicalResult
  matchAndRewrite(ReturnOp op, mlir::PatternRewriter &rewriter) const override {
    rewriter.replaceOpWithNewOp<mlir::func::ReturnOp>(op, op.getOperands());
    return mlir::success();
  }
};

struct EquationCallOpLowering : public FMI3OpRewritePattern<EquationCallOp> {
  using FMI3OpRewritePattern<EquationCallOp>::FMI3OpRewritePattern;

  mlir::LogicalResult
  matchAndRewrite(EquationCallOp op, mlir::PatternRewriter &rewriter) const override {

    mlir::FlatSymbolRefAttr eqName = mlir::FlatSymbolRefAttr::get(rewriter.getContext(), op.getEqName());

    // check indexSet
    const IndexSet &indices = op.getIndices();
    if(indices.empty()){
      rewriter.replaceOpWithNewOp<mlir::func::CallOp>(op, eqName.getValue(), mlir::TypeRange(), mlir::ValueRange());
    }else{
      for (const MultidimensionalRange &range :
           llvm::make_range(indices.rangesBegin(), indices.rangesEnd())) {
        llvm::SmallVector<mlir::Value, 10> boundaries;

        for (size_t i = 0, e = range.rank(); i < e; ++i) {
          boundaries.push_back(rewriter.create<mlir::arith::ConstantOp>(
              op.getLoc(), rewriter.getIndexAttr(range[i].getBegin())));

          boundaries.push_back(rewriter.create<mlir::arith::ConstantOp>(
              op.getLoc(), rewriter.getIndexAttr(range[i].getEnd())));
        }
        rewriter.replaceOpWithNewOp<mlir::func::CallOp>(op, eqName,
                                            mlir::TypeRange(), boundaries);
      }
    }
    return mlir::success();
  }
};

struct GetVariableOpLowering : public FMI3OpRewritePattern<GetVariableOp> {
  using FMI3OpRewritePattern<GetVariableOp>::FMI3OpRewritePattern;

  mlir::LogicalResult
  matchAndRewrite(GetVariableOp op, mlir::PatternRewriter &rewriter) const override {
    // TODO: OP to return Global Variable Memref -> but it returns a copy (malloc) of the requested one (NOT SUITABLE FOR SETTER)
    // maybe then can me used for multi-instance
    llvm::SmallVector<mlir::memref::GetGlobalOp, 1> globalGets;
    op.walk([&](mlir::memref::GetGlobalOp globalGet){
      globalGets.push_back(globalGet);
    });
    if(!globalGets.empty()){
      auto globalGet = globalGets[0];
      std::string funcName = getGetVariableFuncName(op.getValueReference());
      auto funcOp = rewriter.create<mlir::func::FuncOp>(
        op.getLoc(), funcName, rewriter.getFunctionType(mlir::TypeRange(), globalGet.getType()));
      mlir::Block *entryBlock = funcOp.addEntryBlock();
      rewriter.setInsertionPointToStart(entryBlock);
      mlir::Value reference = rewriter.create<mlir::memref::GetGlobalOp>(
        op.getLoc(), globalGet.getType(), globalGet.getName());
      rewriter.create<mlir::func::ReturnOp>(op.getLoc(), reference);
      rewriter.setInsertionPointAfter(funcOp);
      rewriter.eraseOp(op);
    }
    return mlir::success();
  }
};


} // namespace



namespace {
class FMI3ToFuncConversionPass
    : public mlir::impl::FMI3ToFuncConversionPassBase<
          FMI3ToFuncConversionPass> {
public:
  using FMI3ToFuncConversionPassBase<
      FMI3ToFuncConversionPass>::FMI3ToFuncConversionPassBase;

  void runOnOperation() override;

private:
  mlir::LogicalResult convertOps();
};
} // namespace

void FMI3ToFuncConversionPass::runOnOperation() {
  if (mlir::failed(convertOps())) {
    return signalPassFailure();
  }
}

mlir::LogicalResult FMI3ToFuncConversionPass::convertOps() {
  mlir::ConversionTarget target(getContext());

  target.addIllegalOp<InstantiationTokenOp, RealBitWidthOp, IntegerBitWidthOp, FloatVarsOp, IntVarsOp, BoolVarsOp, VariableSizesOp,
    VariableOp, GetVariableOp, VariableSetterOp, CopyInOp, VariableGetterOp, CopyFromOp, StartsOp, ReturnOp, EquationCallOp, UpdateICOp, UpdateConditionOp, InputListOp>();

  target.markUnknownOpDynamicallyLegal(
      [](mlir::Operation *op) { return true; });

  mlir::RewritePatternSet patterns(&getContext());

  patterns
      .insert<InstantiationTokenOpLowering, RealBitWidthOpLowering, IntegerBitWidthOpLowering, FloatVarsOpLowering, IntVarsOpLowering, BoolVarsOpLowering, VariableSizesOpLowering,
        VariableOpLowering, GetVariableOpLowering, VariableSetterOpLowering, VariableGetterOpLowering, CopyInOpLowering, CopyFromOpLowering, StartsOpLowering, InputListOpLowering,
        UpdateICOpLowering, UpdateConditionOpLowering,
        ReturnOpLowering, EquationCallOpLowering>(
          &getContext());

  return applyPartialConversion(getOperation(), target, std::move(patterns));
}

namespace mlir {
std::unique_ptr<mlir::Pass> createFMI3ToFuncConversionPass() {
  return std::make_unique<FMI3ToFuncConversionPass>();
}
} // namespace mlir
