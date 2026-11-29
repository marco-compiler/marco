#ifndef MARCO_CODEGEN_LOWERING_MODELICA_ELEMENTLOWERER_H
#define MARCO_CODEGEN_LOWERING_MODELICA_ELEMENTLOWERER_H

#include "marco/AST/Modelica/AST.h"
#include "marco/Codegen/Lowering/Modelica/BridgeInterface.h"
#include "marco/Codegen/Lowering/Modelica/Lowerer.h"

namespace marco::codegen::lowering::modelica {
class ElementLowerer : public Lowerer {
public:
  explicit ElementLowerer(BridgeInterface *bridge);

  [[nodiscard]] mlir::LogicalResult
  lowerElement(const ast::modelica::Node &element,
               ClassNode *classNode) override;
};
} // namespace marco::codegen::lowering::modelica

#endif // MARCO_CODEGEN_LOWERING_MODELICA_ELEMENTLOWERER_H
