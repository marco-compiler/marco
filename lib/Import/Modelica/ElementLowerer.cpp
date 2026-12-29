#include "marco/Import/Modelica/ElementLowerer.h"

using namespace ::marco;
using namespace ::marco::ast::modelica;
using namespace ::marco::import::modelica;
using namespace ::mlir::modelica;

namespace marco::import::modelica {
ElementLowerer::ElementLowerer(BridgeInterface *bridge) : Lowerer(bridge) {}

mlir::LogicalResult ElementLowerer::lowerElement(const Node &element,
                                                 ClassNode *classNode) {
  if (auto classDefinition = element.dyn_cast<ClassDefinition>()) {
    // The elements of a class must have different names.
    ClassNode *child = classNode->getChild(classDefinition->getName());

    if (!child || child->getDefinition() != classDefinition ||
        classNode->getComponents().contains(classDefinition->getName())) {
      return emitError(loc(*classDefinition),
                       "duplicate declaration of '" +
                           classDefinition->getName().str() + "'");
    }

    if (child->getUsage() == ClassUsage::None) {
      return mlir::success();
    }

    // Nested classes are lowered independently, so that their failure
    // doesn't affect the enclosing class.
    lowerClass(child);
    return mlir::success();
  }

  if (auto clause = element.dyn_cast<ComponentClause>()) {
    if (!getClassTree().isUsed(clause, classNode)) {
      return mlir::success();
    }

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
} // namespace marco::import::modelica
