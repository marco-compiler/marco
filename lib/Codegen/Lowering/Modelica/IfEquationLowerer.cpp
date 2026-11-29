#include "marco/Codegen/Lowering/Modelica/IfEquationLowerer.h"
#include "llvm/ADT/ScopeExit.h"

using namespace ::marco;
using namespace ::marco::ast::modelica;
using namespace ::marco::codegen::lowering::modelica;
using namespace ::mlir::modelica;

namespace marco::codegen::lowering::modelica {
IfEquationLowerer::IfEquationLowerer(BridgeInterface *bridge)
    : Lowerer(bridge) {}

mlir::LogicalResult IfEquationLowerer::lower(const IfEquation &equation) {
  return lowerBranch(equation, 0, loc(equation));
}

mlir::LogicalResult IfEquationLowerer::lowerBranch(const IfEquation &equation,
                                                   size_t branch,
                                                   mlir::Location location) {
  auto op = createOp<IfEquationOp>(location, 3);

  // The operation is erased if the lowering of one of its regions fails.
  auto eraseOnFailure = llvm::make_scope_exit([&]() { op.erase(); });

  {
    mlir::OpBuilder::InsertionGuard guard(builder());
    builder().setInsertionPointToStart(&op.getConditionRegion().emplaceBlock());
    auto condition = lowerExpression(*equation.getConditions()[branch]);

    if (mlir::failed(condition)) {
      return mlir::failure();
    }

    builder().create<YieldOp>(location, *condition);
  }

  mlir::OpBuilder::InsertionGuard guard(builder());
  builder().setInsertionPointToStart(&op.getThenRegion().emplaceBlock());

  if (mlir::failed(lowerEquations(equation.getBranch(branch)))) {
    return mlir::failure();
  }

  if (branch + 1 < equation.getNumBranches()) {
    builder().setInsertionPointToStart(&op.getElseRegion().emplaceBlock());

    if (mlir::failed(lowerBranch(equation, branch + 1, location))) {
      return mlir::failure();
    }
  } else if (!equation.getElseEquations().empty()) {
    builder().setInsertionPointToStart(&op.getElseRegion().emplaceBlock());

    if (mlir::failed(lowerEquations(equation.getElseEquations()))) {
      return mlir::failure();
    }
  }

  eraseOnFailure.release();
  return mlir::success();
}
} // namespace marco::codegen::lowering::modelica
