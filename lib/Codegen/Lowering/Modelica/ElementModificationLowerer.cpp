#include "marco/Codegen/Lowering/Modelica/ElementModificationLowerer.h"

using namespace ::marco;
using namespace ::marco::ast::modelica;
using namespace ::marco::codegen::lowering::modelica;
using namespace ::mlir::modelica;

namespace marco::codegen::lowering::modelica {
ElementModificationLowerer::ElementModificationLowerer(BridgeInterface *bridge)
    : Lowerer(bridge) {}

mlir::LogicalResult
ElementModificationLowerer::lower(const ElementModification &modification) {
  mlir::Location location = loc(modification);

  auto modifyOp = createOp<ModifyOp>(location, 1);
  modifyOp.setNameAttr(getSymbolRef(modification.getName()));
  modifyOp.setEach(modification.isEach());
  modifyOp.setFinal(modification.isFinal());

  if (!modification.getDescription().empty()) {
    modifyOp.setDescriptionAttr(
        builder().getStringAttr(modification.getDescription()));
  }

  if (const Modification *nested = modification.getModification()) {
    return lowerModification(*nested, modifyOp.getModificationRegion());
  }

  return mlir::success();
}
} // namespace marco::codegen::lowering::modelica
