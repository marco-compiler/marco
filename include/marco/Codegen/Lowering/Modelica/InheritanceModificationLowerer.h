#ifndef MARCO_CODEGEN_LOWERING_MODELICA_INHERITANCEMODIFICATIONLOWERER_H
#define MARCO_CODEGEN_LOWERING_MODELICA_INHERITANCEMODIFICATIONLOWERER_H

#include "marco/AST/Modelica/AST.h"
#include "marco/Codegen/Lowering/Modelica/BridgeInterface.h"
#include "marco/Codegen/Lowering/Modelica/Lowerer.h"

namespace marco::codegen::lowering::modelica {
class InheritanceModificationLowerer : public Lowerer {
public:
  explicit InheritanceModificationLowerer(BridgeInterface *bridge);

  [[nodiscard]] mlir::LogicalResult
  lower(const ast::modelica::InheritanceModification &modification) override;

protected:
  using Lowerer::lower;
};
} // namespace marco::codegen::lowering::modelica

#endif // MARCO_CODEGEN_LOWERING_MODELICA_INHERITANCEMODIFICATIONLOWERER_H
