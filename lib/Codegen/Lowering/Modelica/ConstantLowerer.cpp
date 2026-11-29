#include "marco/Codegen/Lowering/Modelica/ConstantLowerer.h"

using namespace ::marco;
using namespace ::marco::ast::modelica;
using namespace ::marco::codegen::lowering::modelica;
using namespace ::mlir::modelica;

namespace marco::codegen::lowering::modelica {
ConstantLowerer::ConstantLowerer(BridgeInterface *bridge) : Lowerer(bridge) {}

mlir::FailureOr<mlir::Value>
ConstantLowerer::lower(const IntegerLiteral &literal) {
  mlir::MLIRContext *context = builder().getContext();

  return createConstant(loc(literal),
                        mlir::modelica::IntegerAttr::get(
                            context, IntegerType::get(context),
                            literal.getValue(), getUnit(literal.getUnit())));
}

mlir::FailureOr<mlir::Value>
ConstantLowerer::lower(const RealLiteral &literal) {
  mlir::MLIRContext *context = builder().getContext();

  return createConstant(loc(literal),
                        RealAttr::get(context, RealType::get(context),
                                      llvm::APFloat(literal.getValue()),
                                      getUnit(literal.getUnit())));
}

mlir::FailureOr<mlir::Value>
ConstantLowerer::lower(const StringLiteral &literal) {
  return createConstant(
      loc(literal),
      StringValueAttr::get(builder().getContext(), literal.getValue()));
}

mlir::FailureOr<mlir::Value>
ConstantLowerer::lower(const BooleanLiteral &literal) {
  return createConstant(loc(literal), BooleanAttr::get(builder().getContext(),
                                                       literal.getValue()));
}

mlir::FailureOr<mlir::Value>
ConstantLowerer::createConstant(mlir::Location location,
                                mlir::TypedAttr value) {
  return builder().create<ConstantOp>(location, value).getResult();
}

mlir::StringAttr
ConstantLowerer::getUnit(const std::optional<std::string> &unit) {
  return unit ? builder().getStringAttr(*unit) : mlir::StringAttr();
}
} // namespace marco::codegen::lowering::modelica
