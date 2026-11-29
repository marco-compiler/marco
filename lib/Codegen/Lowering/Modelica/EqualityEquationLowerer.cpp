#include "marco/Codegen/Lowering/Modelica/EqualityEquationLowerer.h"

using namespace ::marco;
using namespace ::marco::ast::modelica;
using namespace ::marco::codegen::lowering::modelica;
using namespace ::mlir::modelica;

namespace marco::codegen::lowering::modelica {
EqualityEquationLowerer::EqualityEquationLowerer(BridgeInterface *bridge)
    : Lowerer(bridge) {}

mlir::LogicalResult
EqualityEquationLowerer::lower(const EqualityEquation &equation) {
  mlir::Location location = loc(equation);

  auto op = createOp<EquationOp>(location, 1);
  mlir::OpBuilder::InsertionGuard guard(builder());
  builder().setInsertionPointToStart(&op.getBodyRegion().emplaceBlock());

  llvm::SmallVector<mlir::Value> lhs;
  llvm::SmallVector<mlir::Value> rhs;

  if (mlir::failed(lowerSides(getOutputs(*equation.getLhs()),
                              *equation.getRhs(), location, lhs, rhs))) {
    op.erase();
    return mlir::failure();
  }

  mlir::Value lhsSide = builder().create<EquationSideOp>(location, lhs);
  mlir::Value rhsSide = builder().create<EquationSideOp>(location, rhs);
  builder().create<EquationSidesOp>(location, lhsSide, rhsSide);
  return mlir::success();
}

mlir::LogicalResult EqualityEquationLowerer::lowerSides(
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

llvm::SmallVector<const Expression *>
EqualityEquationLowerer::getOutputs(const Expression &lhs) {
  llvm::SmallVector<const Expression *> result;

  if (auto outputList = lhs.dyn_cast<OutputList>()) {
    for (const Child<Expression> &element : outputList->getElements()) {
      result.push_back(element.get());
    }
  } else {
    result.push_back(&lhs);
  }

  return result;
}
} // namespace marco::codegen::lowering::modelica
