#include "marco/Codegen/Lowering/Modelica/ExpressionLowerer.h"

using namespace ::marco;
using namespace ::marco::ast::modelica;
using namespace ::marco::codegen::lowering::modelica;
using namespace ::mlir::modelica;

namespace marco::codegen::lowering::modelica {
ExpressionLowerer::ExpressionLowerer(BridgeInterface *bridge)
    : Lowerer(bridge) {}

mlir::FailureOr<llvm::SmallVector<mlir::Value>>
ExpressionLowerer::lower(const Expression &expression) {
  mlir::Location location = loc(expression);

  auto single = [](mlir::FailureOr<mlir::Value> value)
      -> mlir::FailureOr<llvm::SmallVector<mlir::Value>> {
    if (mlir::failed(value)) {
      return mlir::failure();
    }

    return llvm::SmallVector<mlir::Value>{*value};
  };

  if (auto literal = expression.dyn_cast<IntegerLiteral>()) {
    return single(lower(*literal));
  }

  if (auto literal = expression.dyn_cast<RealLiteral>()) {
    return single(lower(*literal));
  }

  if (auto literal = expression.dyn_cast<StringLiteral>()) {
    return single(lower(*literal));
  }

  if (auto literal = expression.dyn_cast<BooleanLiteral>()) {
    return single(lower(*literal));
  }

  if (auto time = expression.dyn_cast<Time>()) {
    return single(lower(*time));
  }

  if (auto end = expression.dyn_cast<End>()) {
    return single(lower(*end));
  }

  if (expression.isa<Colon>()) {
    return emitError(location, "':' can be used only as array subscript");
  }

  if (auto reference = expression.dyn_cast<ComponentReference>()) {
    return single(lower(*reference));
  }

  if (auto operation = expression.dyn_cast<UnaryOperation>()) {
    return single(lower(*operation));
  }

  if (auto operation = expression.dyn_cast<BinaryOperation>()) {
    return single(lower(*operation));
  }

  if (auto range = expression.dyn_cast<Range>()) {
    return single(lower(*range));
  }

  if (auto ifExpression = expression.dyn_cast<IfExpression>()) {
    return single(lower(*ifExpression));
  }

  if (auto call = expression.dyn_cast<Call>()) {
    return lower(*call);
  }

  if (auto constructor = expression.dyn_cast<ArrayConstructor>()) {
    return single(lower(*constructor));
  }

  if (auto concatenation = expression.dyn_cast<ArrayConcatenation>()) {
    return single(lower(*concatenation));
  }

  if (expression.isa<OutputList>()) {
    return emitError(location, "lists of outputs can be used only as "
                               "left-hand side of equations and assignments");
  }

  if (auto subscripted = expression.dyn_cast<Subscripted>()) {
    return single(lower(*subscripted));
  }

  if (auto access = expression.dyn_cast<MemberAccess>()) {
    return single(lower(*access));
  }

  if (expression.isa<FunctionPartialApplication>()) {
    return emitError(location,
                     "function partial application is not supported yet");
  }

  return emitError(location, "unexpected expression");
}
} // namespace marco::codegen::lowering::modelica
