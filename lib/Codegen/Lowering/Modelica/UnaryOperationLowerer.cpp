#include "marco/Codegen/Lowering/Modelica/UnaryOperationLowerer.h"

using namespace ::marco;
using namespace ::marco::ast::modelica;
using namespace ::marco::codegen::lowering::modelica;
using namespace ::mlir::modelica;

namespace marco::codegen::lowering::modelica {
UnaryOperationLowerer::UnaryOperationLowerer(BridgeInterface *bridge)
    : Lowerer(bridge) {}

mlir::FailureOr<mlir::Value>
UnaryOperationLowerer::lower(const UnaryOperation &operation) {
  mlir::Location location = loc(operation);

  auto operand = lowerExpression(*operation.getOperand());

  if (mlir::failed(operand)) {
    return mlir::failure();
  }

  // Overloaded operators of operator records.
  if (getObjectClass(operand->getType())) {
    llvm::StringRef name;

    switch (operation.getOperator()) {
    case UnaryOperator::Plus:
    case UnaryOperator::PlusEW:
      return operand;

    case UnaryOperator::Minus:
    case UnaryOperator::MinusEW:
      name = "'-'";
      break;

    case UnaryOperator::Not:
      name = "'not'";
      break;
    }

    auto overloaded = lowerOverloadedOperator(name, *operand, location);

    if (mlir::failed(overloaded)) {
      return mlir::failure();
    }

    return **overloaded;
  }

  switch (operation.getOperator()) {
  case UnaryOperator::Plus:
  case UnaryOperator::PlusEW:
    return operand;

  case UnaryOperator::Minus:
  case UnaryOperator::MinusEW:
    return createInferred<NegateOp>(location, *operand);

  case UnaryOperator::Not:
    return createInferred<NotOp>(location, *operand);
  }

  llvm_unreachable("Unknown unary operator");
}
} // namespace marco::codegen::lowering::modelica
