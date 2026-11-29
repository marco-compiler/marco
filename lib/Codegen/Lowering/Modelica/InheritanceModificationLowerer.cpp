#include "marco/Codegen/Lowering/Modelica/InheritanceModificationLowerer.h"
#include "llvm/ADT/ScopeExit.h"

using namespace ::marco;
using namespace ::marco::ast::modelica;
using namespace ::marco::codegen::lowering::modelica;
using namespace ::mlir::modelica;

namespace marco::codegen::lowering::modelica {
InheritanceModificationLowerer::InheritanceModificationLowerer(
    BridgeInterface *bridge)
    : Lowerer(bridge) {}

mlir::LogicalResult InheritanceModificationLowerer::lower(
    const InheritanceModification &modification) {
  mlir::Location location = loc(modification);

  if (!modification.isConnect()) {
    auto deselectOp = createOp<DeselectOp>(location);
    deselectOp.setComponentAttr(mlir::FlatSymbolRefAttr::get(
        builder().getContext(), modification.getComponent()));

    return mlir::success();
  }

  auto deselectOp = createOp<DeselectConnectOp>(location, 1);

  // The deselection is erased if the lowering of the connection fails.
  auto eraseOnFailure = llvm::make_scope_exit([&]() { deselectOp.erase(); });

  {
    mlir::OpBuilder::InsertionGuard guard(builder());
    builder().setInsertionPointToStart(
        &deselectOp.getBodyRegion().emplaceBlock());
    auto lhs = lowerExpression(*modification.getConnectLhs());

    if (mlir::failed(lhs)) {
      return mlir::failure();
    }

    auto rhs = lowerExpression(*modification.getConnectRhs());

    if (mlir::failed(rhs)) {
      return mlir::failure();
    }

    builder().create<YieldOp>(location, mlir::ValueRange{*lhs, *rhs});
  }

  eraseOnFailure.release();

  return mlir::success();
}
} // namespace marco::codegen::lowering::modelica
