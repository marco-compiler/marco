#ifndef MARCO_CODEGEN_LOWERING_MODELICA_ELEMENTREDECLARATIONLOWERER_H
#define MARCO_CODEGEN_LOWERING_MODELICA_ELEMENTREDECLARATIONLOWERER_H

#include "marco/AST/Modelica/AST.h"
#include "marco/Codegen/Lowering/Modelica/BridgeInterface.h"
#include "marco/Codegen/Lowering/Modelica/Lowerer.h"

namespace marco::codegen::lowering::modelica {
class ElementRedeclarationLowerer : public Lowerer {
public:
  explicit ElementRedeclarationLowerer(BridgeInterface *bridge);

  [[nodiscard]] mlir::LogicalResult
  lower(const ast::modelica::ElementRedeclaration &redeclaration) override;

protected:
  using Lowerer::lower;
};
} // namespace marco::codegen::lowering::modelica

#endif // MARCO_CODEGEN_LOWERING_MODELICA_ELEMENTREDECLARATIONLOWERER_H
