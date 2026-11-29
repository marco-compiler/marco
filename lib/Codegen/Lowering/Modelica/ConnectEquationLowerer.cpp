#include "marco/Codegen/Lowering/Modelica/ConnectEquationLowerer.h"
#include "llvm/ADT/ScopeExit.h"

using namespace ::marco;
using namespace ::marco::ast::modelica;
using namespace ::marco::codegen::lowering::modelica;
using namespace ::mlir::modelica;

namespace marco::codegen::lowering::modelica {
ConnectEquationLowerer::ConnectEquationLowerer(BridgeInterface *bridge)
    : Lowerer(bridge) {}

mlir::LogicalResult
ConnectEquationLowerer::lower(const ConnectEquation &equation) {
  mlir::Location location = loc(equation);

  auto op = createOp<ConnectOp>(location, 1);

  // The equation is erased if the lowering of the connected references
  // fails.
  auto eraseOnFailure = llvm::make_scope_exit([&]() { op.erase(); });

  {
    mlir::OpBuilder::InsertionGuard guard(builder());
    builder().setInsertionPointToStart(&op.getBodyRegion().emplaceBlock());

    auto lhs = lowerExpression(*equation.getLhs());

    if (mlir::failed(lhs)) {
      return mlir::failure();
    }

    auto rhs = lowerExpression(*equation.getRhs());

    if (mlir::failed(rhs)) {
      return mlir::failure();
    }

    builder().create<YieldOp>(location, mlir::ValueRange{*lhs, *rhs});
  }

  eraseOnFailure.release();
  return mlir::success();
}
} // namespace marco::codegen::lowering::modelica
