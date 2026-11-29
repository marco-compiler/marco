#include "marco/Codegen/Lowering/Modelica/WhileStatementLowerer.h"
#include "llvm/ADT/ScopeExit.h"

using namespace ::marco;
using namespace ::marco::ast::modelica;
using namespace ::marco::codegen::lowering::modelica;
using namespace ::mlir::modelica;

namespace marco::codegen::lowering::modelica {
WhileStatementLowerer::WhileStatementLowerer(BridgeInterface *bridge)
    : Lowerer(bridge) {}

mlir::LogicalResult
WhileStatementLowerer::lower(const WhileStatement &statement) {
  mlir::Location location = loc(statement);

  auto op = createOp<WhileOp>(location, 2);

  // The operation is erased if the lowering of one of its regions fails.
  auto eraseOnFailure = llvm::make_scope_exit([&]() { op.erase(); });

  {
    mlir::OpBuilder::InsertionGuard guard(builder());
    builder().setInsertionPointToStart(&op.getConditionRegion().emplaceBlock());
    auto condition = lowerExpression(*statement.getCondition());

    if (mlir::failed(condition)) {
      return mlir::failure();
    }

    builder().create<YieldOp>(location, *condition);
  }

  mlir::OpBuilder::InsertionGuard guard(builder());
  builder().setInsertionPointToStart(&op.getBodyRegion().emplaceBlock());

  if (mlir::failed(lowerStatements(statement.getStatements()))) {
    return mlir::failure();
  }

  eraseOnFailure.release();
  return mlir::success();
}
} // namespace marco::codegen::lowering::modelica
