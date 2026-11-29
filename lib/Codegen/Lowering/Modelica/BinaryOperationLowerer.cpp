#include "marco/Codegen/Lowering/Modelica/BinaryOperationLowerer.h"

using namespace ::marco;
using namespace ::marco::ast::modelica;
using namespace ::marco::codegen::lowering::modelica;
using namespace ::mlir::modelica;

namespace marco::codegen::lowering::modelica {
BinaryOperationLowerer::BinaryOperationLowerer(BridgeInterface *bridge)
    : Lowerer(bridge) {}

mlir::FailureOr<mlir::Value>
BinaryOperationLowerer::lower(const BinaryOperation &operation) {
  mlir::Location location = loc(operation);

  auto lhs = lowerExpression(*operation.getLhs());

  if (mlir::failed(lhs)) {
    return mlir::failure();
  }

  auto rhs = lowerExpression(*operation.getRhs());

  if (mlir::failed(rhs)) {
    return mlir::failure();
  }

  llvm::SmallVector<mlir::Value, 2> operands = {*lhs, *rhs};

  // Overloaded operators of operator records.
  if (getObjectClass(lhs->getType()) || getObjectClass(rhs->getType())) {
    static const llvm::DenseMap<int, llvm::StringRef> names = {
        {static_cast<int>(BinaryOperator::Add), "'+'"},
        {static_cast<int>(BinaryOperator::AddEW), "'+'"},
        {static_cast<int>(BinaryOperator::Sub), "'-'"},
        {static_cast<int>(BinaryOperator::SubEW), "'-'"},
        {static_cast<int>(BinaryOperator::Mul), "'*'"},
        {static_cast<int>(BinaryOperator::MulEW), "'*'"},
        {static_cast<int>(BinaryOperator::Div), "'/'"},
        {static_cast<int>(BinaryOperator::DivEW), "'/'"},
        {static_cast<int>(BinaryOperator::Pow), "'^'"},
        {static_cast<int>(BinaryOperator::PowEW), "'^'"},
        {static_cast<int>(BinaryOperator::Equal), "'=='"},
        {static_cast<int>(BinaryOperator::NotEqual), "'<>'"},
        {static_cast<int>(BinaryOperator::Less), "'<'"},
        {static_cast<int>(BinaryOperator::LessEqual), "'<='"},
        {static_cast<int>(BinaryOperator::Greater), "'>'"},
        {static_cast<int>(BinaryOperator::GreaterEqual), "'>='"},
        {static_cast<int>(BinaryOperator::And), "'and'"},
        {static_cast<int>(BinaryOperator::Or), "'or'"}};

    auto it = names.find(static_cast<int>(operation.getOperator()));

    if (it == names.end()) {
      return emitError(location, "the operator can't be applied to records");
    }

    auto overloaded = lowerOverloadedOperator(it->second, operands, location);

    if (mlir::failed(overloaded)) {
      return mlir::failure();
    }

    return **overloaded;
  }

  switch (operation.getOperator()) {
  case BinaryOperator::Add:
    return createInferred<AddOp>(location, operands);

  case BinaryOperator::AddEW:
    return createInferred<AddEWOp>(location, operands);

  case BinaryOperator::Sub:
    return createInferred<SubOp>(location, operands);

  case BinaryOperator::SubEW:
    return createInferred<SubEWOp>(location, operands);

  case BinaryOperator::Mul:
    return createInferred<MulOp>(location, operands);

  case BinaryOperator::MulEW:
    return createInferred<MulEWOp>(location, operands);

  case BinaryOperator::Div:
    return createInferred<DivOp>(location, operands);

  case BinaryOperator::DivEW:
    return createInferred<DivEWOp>(location, operands);

  case BinaryOperator::Pow:
    return createInferred<PowOp>(location, operands);

  case BinaryOperator::PowEW:
    return createInferred<PowEWOp>(location, operands);

  case BinaryOperator::Equal:
    return createInferred<EqOp>(location, operands);

  case BinaryOperator::NotEqual:
    return createInferred<NotEqOp>(location, operands);

  case BinaryOperator::Less:
    return createInferred<LtOp>(location, operands);

  case BinaryOperator::LessEqual:
    return createInferred<LteOp>(location, operands);

  case BinaryOperator::Greater:
    return createInferred<GtOp>(location, operands);

  case BinaryOperator::GreaterEqual:
    return createInferred<GteOp>(location, operands);

  case BinaryOperator::And:
    return createInferred<AndOp>(location, operands);

  case BinaryOperator::Or:
    return createInferred<OrOp>(location, operands);
  }

  llvm_unreachable("Unknown binary operator");
}
} // namespace marco::codegen::lowering::modelica
