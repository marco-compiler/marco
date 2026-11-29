#include "marco/Codegen/Lowering/Modelica/AssignmentStatementLowerer.h"

using namespace ::marco;
using namespace ::marco::ast::modelica;
using namespace ::marco::codegen::lowering::modelica;
using namespace ::mlir::modelica;

namespace marco::codegen::lowering::modelica {
AssignmentStatementLowerer::AssignmentStatementLowerer(BridgeInterface *bridge)
    : Lowerer(bridge) {}

mlir::LogicalResult AssignmentStatementLowerer::lowerAssignment(
    llvm::ArrayRef<const Expression *> destinations, const Expression &value,
    mlir::Location location) {
  auto op = createOp<AssignmentOp>(location, 1);
  mlir::OpBuilder::InsertionGuard guard(builder());
  builder().setInsertionPointToStart(&op.getBodyRegion().emplaceBlock());

  llvm::SmallVector<mlir::Value> lhs;
  llvm::SmallVector<mlir::Value> rhs;

  if (mlir::failed(lowerSides(destinations, value, location, lhs, rhs))) {
    op.erase();
    return mlir::failure();
  }

  builder().create<AssignmentSidesOp>(location, lhs, rhs);
  return mlir::success();
}

mlir::LogicalResult
AssignmentStatementLowerer::lower(const AssignmentStatement &statement) {
  return lowerAssignment({statement.getDestination()}, *statement.getValue(),
                         loc(statement));
}

mlir::LogicalResult AssignmentStatementLowerer::lower(
    const MultipleAssignmentStatement &statement) {
  llvm::SmallVector<const Expression *> destinations;

  for (const Child<Expression> &destination : statement.getDestinations()) {
    destinations.push_back(destination.get());
  }

  return lowerAssignment(destinations, *statement.getCall(), loc(statement));
}

mlir::LogicalResult AssignmentStatementLowerer::lowerSides(
    llvm::ArrayRef<const Expression *> lhs, const Expression &rhs,
    mlir::Location location, llvm::SmallVectorImpl<mlir::Value> &lhsValues,
    llvm::SmallVectorImpl<mlir::Value> &rhsValues) {
  llvm::SmallVector<size_t> positions;

  for (auto [index, expression] : llvm::enumerate(lhs)) {
    if (!expression) {
      continue;
    }

    auto value = lowerExpression(*expression);

    if (mlir::failed(value)) {
      return mlir::failure();
    }

    lhsValues.push_back(*value);
    positions.push_back(index);
  }

  if (lhs.size() == 1) {
    auto value = lowerExpression(rhs);

    if (mlir::failed(value)) {
      return mlir::failure();
    }

    rhsValues.push_back(*value);
    return mlir::success();
  }

  auto results = lower(rhs);

  if (mlir::failed(results)) {
    return mlir::failure();
  }

  if (results->size() < lhs.size()) {
    return emitError(location, "the right-hand side has " +
                                   llvm::Twine(results->size()) +
                                   " values, but " + llvm::Twine(lhs.size()) +
                                   " are expected");
  }

  for (size_t position : positions) {
    rhsValues.push_back((*results)[position]);
  }

  return mlir::success();
}
} // namespace marco::codegen::lowering::modelica
