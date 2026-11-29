#include "marco/Codegen/Lowering/Modelica/ExtendsClauseLowerer.h"

using namespace ::marco;
using namespace ::marco::ast::modelica;
using namespace ::marco::codegen::lowering::modelica;
using namespace ::mlir::modelica;

namespace marco::codegen::lowering::modelica {
ExtendsClauseLowerer::ExtendsClauseLowerer(BridgeInterface *bridge)
    : Lowerer(bridge) {}

mlir::LogicalResult ExtendsClauseLowerer::lower(const ExtendsClause &clause) {
  auto extendsOp = createOp<ExtendsOp>(loc(clause), 2);
  extendsOp.setBaseClassAttr(getSymbolRef(clause.getBaseClass()));
  extendsOp.setAccess(clause.isProtected() ? Access::Protected
                                           : Access::Public);

  if (auto annotation = getAnnotation(clause.getAnnotation())) {
    extendsOp.setAnnotationAttr(annotation);
  }

  if (const ClassModification *modification = clause.getClassModification()) {
    if (mlir::failed(lowerClassModification(
            *modification, extendsOp.getModificationRegion()))) {
      extendsOp.erase();
      return mlir::failure();
    }
  }

  return mlir::success();
}
} // namespace marco::codegen::lowering::modelica
