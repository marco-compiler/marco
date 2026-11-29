#include "marco/Codegen/Lowering/Modelica/ElementRedeclarationLowerer.h"

using namespace ::marco;
using namespace ::marco::ast::modelica;
using namespace ::marco::codegen::lowering::modelica;
using namespace ::mlir::modelica;

namespace marco::codegen::lowering::modelica {
ElementRedeclarationLowerer::ElementRedeclarationLowerer(
    BridgeInterface *bridge)
    : Lowerer(bridge) {}

mlir::LogicalResult
ElementRedeclarationLowerer::lower(const ElementRedeclaration &redeclaration) {
  ElementPrefixes prefixes;
  prefixes.isRedeclare = redeclaration.isRedeclare();
  prefixes.isFinal = redeclaration.isFinal();
  prefixes.isReplaceable = redeclaration.isReplaceable();

  if (auto classDefinition =
          redeclaration.getElement()->dyn_cast<ClassDefinition>()) {
    return lowerClassDefinition(*classDefinition, nullptr, getScope(), prefixes,
                                redeclaration.isEach(),
                                redeclaration.getConstrainingClause());
  }

  auto clause = redeclaration.getElement()->cast<ComponentClause>();
  const ComponentDeclaration &declaration = *clause->getDeclarations()[0];

  Element component;
  component.kind = Element::Kind::Component;
  component.clause = clause;
  component.declaration = &declaration;
  component.owner = getScope();

  return lowerComponent(*clause, declaration, prefixes, redeclaration.isEach(),
                        component, redeclaration.getConstrainingClause());
}
} // namespace marco::codegen::lowering::modelica
