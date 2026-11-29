#include "marco/Codegen/Lowering/Modelica/IfStatementLowerer.h"
#include "llvm/ADT/ScopeExit.h"

using namespace ::marco;
using namespace ::marco::ast::modelica;
using namespace ::marco::codegen::lowering::modelica;
using namespace ::mlir::modelica;

namespace marco::codegen::lowering::modelica {
IfStatementLowerer::IfStatementLowerer(BridgeInterface *bridge)
    : Lowerer(bridge) {}

mlir::LogicalResult IfStatementLowerer::lower(const IfStatement &statement) {
  return lowerBranch(statement, 0, loc(statement));
}

mlir::LogicalResult
IfStatementLowerer::lowerBranch(const IfStatement &statement, size_t branch,
                                mlir::Location location) {
  auto op = createOp<IfOp>(location, 3);

  // The operation is erased if the lowering of one of its regions fails.
  auto eraseOnFailure = llvm::make_scope_exit([&]() { op.erase(); });

  {
    mlir::OpBuilder::InsertionGuard guard(builder());
    builder().setInsertionPointToStart(&op.getConditionRegion().emplaceBlock());
    auto condition = lowerExpression(*statement.getConditions()[branch]);

    if (mlir::failed(condition)) {
      return mlir::failure();
    }

    builder().create<YieldOp>(location, *condition);
  }

  mlir::OpBuilder::InsertionGuard guard(builder());
  builder().setInsertionPointToStart(&op.getThenRegion().emplaceBlock());

  if (mlir::failed(lowerStatements(statement.getBranch(branch)))) {
    return mlir::failure();
  }

  if (branch + 1 < statement.getNumBranches()) {
    builder().setInsertionPointToStart(&op.getElseRegion().emplaceBlock());

    if (mlir::failed(lowerBranch(statement, branch + 1, location))) {
      return mlir::failure();
    }
  } else if (!statement.getElseStatements().empty()) {
    builder().setInsertionPointToStart(&op.getElseRegion().emplaceBlock());

    if (mlir::failed(lowerStatements(statement.getElseStatements()))) {
      return mlir::failure();
    }
  }

  eraseOnFailure.release();
  return mlir::success();
}
} // namespace marco::codegen::lowering::modelica
