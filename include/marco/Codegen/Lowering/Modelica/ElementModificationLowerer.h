#ifndef MARCO_CODEGEN_LOWERING_MODELICA_ELEMENTMODIFICATIONLOWERER_H
#define MARCO_CODEGEN_LOWERING_MODELICA_ELEMENTMODIFICATIONLOWERER_H

#include "marco/AST/Modelica/AST.h"
#include "marco/Codegen/Lowering/Modelica/BridgeInterface.h"
#include "marco/Codegen/Lowering/Modelica/Lowerer.h"

namespace marco::codegen::lowering::modelica {
class ElementModificationLowerer : public Lowerer {
public:
  explicit ElementModificationLowerer(BridgeInterface *bridge);

  [[nodiscard]] mlir::LogicalResult
  lower(const ast::modelica::ElementModification &modification) override;

protected:
  using Lowerer::lower;
};
} // namespace marco::codegen::lowering::modelica

#endif // MARCO_CODEGEN_LOWERING_MODELICA_ELEMENTMODIFICATIONLOWERER_H
