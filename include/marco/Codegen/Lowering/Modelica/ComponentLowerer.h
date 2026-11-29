#ifndef MARCO_CODEGEN_LOWERING_MODELICA_COMPONENTLOWERER_H
#define MARCO_CODEGEN_LOWERING_MODELICA_COMPONENTLOWERER_H

#include "marco/AST/Modelica/AST.h"
#include "marco/Codegen/Lowering/Modelica/BridgeInterface.h"
#include "marco/Codegen/Lowering/Modelica/Lowerer.h"

namespace marco::codegen::lowering::modelica {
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
} // namespace marco::codegen::lowering::modelica

#endif // MARCO_CODEGEN_LOWERING_MODELICA_COMPONENTLOWERER_H
