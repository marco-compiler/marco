#include "marco/Dialect/FMI3/IR/Ops.h"
#include "marco/Dialect/FMI3/IR/Dialect.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/OpImplementation.h"
#include "mlir/Interfaces/FunctionImplementation.h"

using namespace ::mlir::fmi3;
#define GET_OP_CLASSES
#include "marco/Dialect/FMI3/IR/Ops.cpp.inc"


//===---------------------------------------------------------------------===//
// VariableSetterOp
namespace mlir::fmi3 {
void VariableSetterOp::build(mlir::OpBuilder &builder, mlir::OperationState &state,
                       llvm::StringRef name, mlir::FunctionType functionType) {
  state.addAttribute(mlir::SymbolTable::getSymbolAttrName(),
                     builder.getStringAttr(name));

  state.addAttribute(getFunctionTypeAttrName(state.name),
                     mlir::TypeAttr::get(functionType));

  state.addRegion();
}
}

//===---------------------------------------------------------------------===//
// VariableGetterOp
namespace mlir::fmi3 {
void VariableGetterOp::build(mlir::OpBuilder &builder, mlir::OperationState &state,
                       llvm::StringRef name, mlir::FunctionType functionType) {
  state.addAttribute(mlir::SymbolTable::getSymbolAttrName(),
                     builder.getStringAttr(name));

  state.addAttribute(getFunctionTypeAttrName(state.name),
                     mlir::TypeAttr::get(functionType));

  state.addRegion();
}
}

//===---------------------------------------------------------------------===//
// ReturnOp

namespace mlir::fmi3 {
void ReturnOp::build(mlir::OpBuilder &builder, mlir::OperationState &state) {
  build(builder, state, {});
}
} // namespace mlir::fmi3
