#ifndef MARCO_IMPORT_MODELICA_COMPONENTLOWERER_H
#define MARCO_IMPORT_MODELICA_COMPONENTLOWERER_H

#include "marco/AST/Modelica/AST.h"
#include "marco/Import/Modelica/BridgeInterface.h"
#include "marco/Import/Modelica/Lowerer.h"

namespace marco::import::modelica {
class ComponentLowerer : public Lowerer {
public:
  explicit ComponentLowerer(BridgeInterface *bridge);

  [[nodiscard]] mlir::LogicalResult
  lower(const ast::modelica::ComponentClause &clause,
        ClassNode *classNode) override;

  [[nodiscard]] mlir::LogicalResult
  lowerComponent(const ast::modelica::ComponentClause &clause,
                 const ast::modelica::ComponentDeclaration &declaration,
                 const ast::modelica::ElementPrefixes &prefixes, bool isEach,
                 const Element &element,
                 const ast::modelica::ConstrainingClause *constraint) override;

protected:
  using Lowerer::lower;

private:
  /// Set the prefixes of the element declaration on the operation
  /// representing the component.
  void setElementPrefixes(mlir::modelica::ComponentOp op,
                          const ast::modelica::ElementPrefixes &prefixes,
                          bool isEach);
};
} // namespace marco::import::modelica

#endif // MARCO_IMPORT_MODELICA_COMPONENTLOWERER_H
