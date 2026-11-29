#include "marco/Codegen/Lowering/Modelica/ForStatementLowerer.h"

using namespace ::marco;
using namespace ::marco::ast::modelica;
using namespace ::marco::codegen::lowering::modelica;
using namespace ::mlir::modelica;

namespace marco::codegen::lowering::modelica {
ForStatementLowerer::ForStatementLowerer(BridgeInterface *bridge)
    : Lowerer(bridge) {}

mlir::LogicalResult ForStatementLowerer::lower(const ForStatement &statement) {
  return lowerLoop(statement, 0, loc(statement));
}

mlir::LogicalResult
ForStatementLowerer::lowerLoop(const ForStatement &statement, size_t position,
                               mlir::Location location) {
  ChildrenRef<ForIndex> indices = statement.getIndices();

  if (position == indices.size()) {
    return lowerStatements(statement.getStatements());
  }

  const ForIndex &index = *indices[position];
  auto op = createOp<ForOp>(location, 2);

  mlir::Type inductionType = IntegerType::get(builder().getContext());

  if (const Expression *range = index.getRange()) {
    mlir::FailureOr<mlir::Value> rangeValue;

    {
      mlir::OpBuilder::InsertionGuard guard(builder());
      builder().setInsertionPointToStart(&op.getRangeRegion().emplaceBlock());
      rangeValue = lowerExpression(*range);

      if (mlir::succeeded(rangeValue)) {
        builder().create<YieldOp>(location, *rangeValue);
      }
    }

    if (mlir::failed(rangeValue)) {
      op.erase();
      return mlir::failure();
    }

    auto tensorType =
        mlir::dyn_cast<mlir::RankedTensorType>(rangeValue->getType());

    if (!tensorType || tensorType.getRank() != 1) {
      op.erase();
      return emitError(loc(index), "the range of a loop must be a vector");
    }

    inductionType = tensorType.getElementType();
  }

  mlir::Block *body = &op.getBodyRegion().emplaceBlock();
  mlir::Value inductionVariable = body->addArgument(inductionType, loc(index));

  mlir::OpBuilder::InsertionGuard guard(builder());
  builder().setInsertionPointToStart(body);
  pushIterator(index.getName(), inductionVariable);

  mlir::LogicalResult result = lowerLoop(statement, position + 1, location);

  popIterator();

  if (mlir::failed(result)) {
    op.erase();
  }

  return result;
}
} // namespace marco::codegen::lowering::modelica
