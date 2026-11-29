#include "marco/Codegen/Lowering/Modelica/ModificationLowerer.h"

using namespace ::marco;
using namespace ::marco::ast::modelica;
using namespace ::marco::codegen::lowering::modelica;
using namespace ::mlir::modelica;

namespace marco::codegen::lowering::modelica {
ModificationLowerer::ModificationLowerer(BridgeInterface *bridge)
    : Lowerer(bridge) {}

void ModificationLowerer::setInsertionPointToRegionEnd(mlir::Region &region) {
  if (region.empty()) {
    region.emplaceBlock();
  }

  builder().setInsertionPointToEnd(&region.front());
}

mlir::LogicalResult ModificationLowerer::lowerClassModification(
    const ClassModification &modification, mlir::Region &region) {
  mlir::OpBuilder::InsertionGuard guard(builder());
  setInsertionPointToRegionEnd(region);

  for (const Child<Argument> &argument : modification.getArguments()) {
    if (mlir::failed(lower(*argument))) {
      return mlir::failure();
    }
  }

  return mlir::success();
}

mlir::LogicalResult
ModificationLowerer::lowerModification(const Modification &modification,
                                       mlir::Region &region) {
  if (const ClassModification *classModification =
          modification.getClassModification()) {
    if (mlir::failed(lowerClassModification(*classModification, region))) {
      return mlir::failure();
    }
  }

  if (!modification.isBreak() && !modification.getValue()) {
    return mlir::success();
  }

  mlir::OpBuilder::InsertionGuard guard(builder());
  setInsertionPointToRegionEnd(region);
  mlir::Location location = loc(modification);

  if (modification.isBreak()) {
    builder().create<BindOp>(location, mlir::Value(), true);
    return mlir::success();
  }

  auto value = lowerExpression(*modification.getValue());

  if (mlir::failed(value)) {
    return mlir::failure();
  }

  builder().create<BindOp>(location, *value, false);
  return mlir::success();
}

mlir::LogicalResult ModificationLowerer::lower(const Argument &argument) {
  if (auto modification = argument.dyn_cast<ElementModification>()) {
    return lower(*modification);
  }

  if (auto redeclaration = argument.dyn_cast<ElementRedeclaration>()) {
    return lower(*redeclaration);
  }

  return lower(*argument.cast<InheritanceModification>());
}
} // namespace marco::codegen::lowering::modelica
