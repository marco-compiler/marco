#include "marco/Dialect/FMI3/IR/Ops.h"
#include "marco/Dialect/FMI3/IR/Dialect.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/OpImplementation.h"
#include "mlir/Interfaces/FunctionImplementation.h"

using namespace ::mlir::fmi3;

//===---------------------------------------------------------------------===//
// IndexSet
bool parseIndices(mlir::OpAsmParser &parser, IndexSet &prop) {
  return mlir::failed(::mlir::modeling::parse(parser, prop));
}
void printIndices(mlir::OpAsmPrinter &printer, mlir::Operation *op,
                              const IndexSet &prop) {
  ::mlir::modeling::print(printer, prop);
}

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

mlir::ParseResult VariableSetterOp::parse(mlir::OpAsmParser &parser,
                                          mlir::OperationState &result) {
  auto buildFuncType =
      [](mlir::Builder &builder, llvm::ArrayRef<mlir::Type> argTypes,
         llvm::ArrayRef<mlir::Type> results,
         mlir::function_interface_impl::VariadicFlag,
         std::string &) { return builder.getFunctionType(argTypes, results); };

  return mlir::function_interface_impl::parseFunctionOp(
      parser, result, false, getFunctionTypeAttrName(result.name),
      buildFuncType, getArgAttrsAttrName(result.name),
      getResAttrsAttrName(result.name));
}

void VariableSetterOp::print(mlir::OpAsmPrinter &printer) {
  mlir::function_interface_impl::printFunctionOp(
      printer, *this, false, getFunctionTypeAttrName(), getArgAttrsAttrName(),
      getResAttrsAttrName());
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

mlir::ParseResult VariableGetterOp::parse(mlir::OpAsmParser &parser,
                                          mlir::OperationState &result) {
  auto buildFuncType =
      [](mlir::Builder &builder, llvm::ArrayRef<mlir::Type> argTypes,
         llvm::ArrayRef<mlir::Type> results,
         mlir::function_interface_impl::VariadicFlag,
         std::string &) { return builder.getFunctionType(argTypes, results); };

  return mlir::function_interface_impl::parseFunctionOp(
      parser, result, false, getFunctionTypeAttrName(result.name),
      buildFuncType, getArgAttrsAttrName(result.name),
      getResAttrsAttrName(result.name));
}

void VariableGetterOp::print(mlir::OpAsmPrinter &printer) {
  mlir::function_interface_impl::printFunctionOp(
      printer, *this, false, getFunctionTypeAttrName(), getArgAttrsAttrName(),
      getResAttrsAttrName());
}

}

//===---------------------------------------------------------------------===//
// // GetVariableOp
// namespace mlir::fmi3 {
// void GetVariableOp::build(mlir::OpBuilder &builder, mlir::OperationState &state,
//                        llvm::StringRef name, mlir::FunctionType functionType) {
//   state.addAttribute(mlir::SymbolTable::getSymbolAttrName(),
//                      builder.getStringAttr(name));

//   state.addAttribute(getFunctionTypeAttrName(state.name),
//                      mlir::TypeAttr::get(functionType));

//   state.addRegion();
// }

// mlir::ParseResult GetVariableOp::parse(mlir::OpAsmParser &parser,
//                                           mlir::OperationState &result) {
//   auto buildFuncType =
//       [](mlir::Builder &builder, llvm::ArrayRef<mlir::Type> argTypes,
//          llvm::ArrayRef<mlir::Type> results,
//          mlir::function_interface_impl::VariadicFlag,
//          std::string &) { return builder.getFunctionType(argTypes, results); };

//   return mlir::function_interface_impl::parseFunctionOp(
//       parser, result, false, getFunctionTypeAttrName(result.name),
//       buildFuncType, getArgAttrsAttrName(result.name),
//       getResAttrsAttrName(result.name));
// }

// void GetVariableOp::print(mlir::OpAsmPrinter &printer) {
//   mlir::function_interface_impl::printFunctionOp(
//       printer, *this, false, getFunctionTypeAttrName(), getArgAttrsAttrName(),
//       getResAttrsAttrName());
// }

// }


//===---------------------------------------------------------------------===//
// ReturnOp

namespace mlir::fmi3 {
void ReturnOp::build(mlir::OpBuilder &builder, mlir::OperationState &state) {
  build(builder, state, {});
}
} // namespace mlir::fmi3
