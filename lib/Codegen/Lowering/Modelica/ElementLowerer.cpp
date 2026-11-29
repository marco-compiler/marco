#include "marco/Codegen/Lowering/Modelica/ElementLowerer.h"

using namespace ::marco;
using namespace ::marco::ast::modelica;
using namespace ::marco::codegen::lowering::modelica;
using namespace ::mlir::modelica;

namespace marco::codegen::lowering::modelica {
ElementLowerer::ElementLowerer(BridgeInterface *bridge) : Lowerer(bridge) {}

mlir::LogicalResult ElementLowerer::lowerElement(const Node &element,
                                                 ClassNode *classNode) {
  if (auto classDefinition = element.dyn_cast<ClassDefinition>()) {
    // Nested classes are lowered independently, so that their failure
    // doesn't affect the enclosing class.
    if (ClassNode *child = classNode->getChild(classDefinition->getName());
        child && child->getDefinition() == classDefinition) {
      lowerClass(child);
    }

    return mlir::success();
  }

  if (auto clause = element.dyn_cast<ComponentClause>()) {
    return lower(*clause, classNode);
  }

  if (auto extendsClause = element.dyn_cast<ExtendsClause>()) {
    return lower(*extendsClause);
  }

  if (auto importClause = element.dyn_cast<ImportClause>()) {
    return lower(*importClause);
  }

  if (auto section = element.dyn_cast<EquationSection>()) {
    return lower(*section);
  }

  if (auto section = element.dyn_cast<AlgorithmSection>()) {
    return lower(*section);
  }

  return emitError(loc(element), "unexpected element");
}
} // namespace marco::codegen::lowering::modelica
