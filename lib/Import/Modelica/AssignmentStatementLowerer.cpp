#include "marco/Import/Modelica/AssignmentStatementLowerer.h"
#include "llvm/Support/raw_ostream.h"

using namespace ::marco;
using namespace ::marco::ast::modelica;
using namespace ::marco::import::modelica;
using namespace ::mlir::modelica;

namespace {
/// Get the textual representation of a type, for the diagnostics.
std::string toString(mlir::Type type) {
  std::string result;
  llvm::raw_string_ostream os(result);
  os << type;
  return result;
}
} // namespace

namespace marco::import::modelica {
AssignmentStatementLowerer::AssignmentStatementLowerer(BridgeInterface *bridge)
    : Lowerer(bridge) {}

mlir::LogicalResult AssignmentStatementLowerer::lowerAssignment(
    llvm::ArrayRef<const Expression *> destinations, const Expression &value,
    mlir::Location location) {
  auto op = createOp<AssignmentOp>(location, 1);
  mlir::OpBuilder::InsertionGuard guard(builder());
  builder().setInsertionPointToStart(&op.getBodyRegion().emplaceBlock());

  for (const Expression *destination : destinations) {
    if (destination && destination->isa<Time>()) {
      op.erase();
      return emitError(loc(*destination), "'time' can't be assigned");
    }
  }

  llvm::SmallVector<mlir::Value> lhs;
  llvm::SmallVector<mlir::Value> rhs;

  if (mlir::failed(lowerSides(destinations, value, location, lhs, rhs))) {
    op.erase();
    return mlir::failure();
  }

  // Integer values can be assigned to Real destinations.
  for (auto [lhsValue, rhsValue] : llvm::zip(lhs, rhs)) {
    if (!isCoercibleTo(rhsValue.getType(), lhsValue.getType())) {
      op.erase();
      return emitError(location, "can't assign a value of type '" +
                                     toString(rhsValue.getType()) +
                                     "' to a destination of type '" +
                                     toString(lhsValue.getType()) + "'");
    }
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
} // namespace marco::import::modelica
