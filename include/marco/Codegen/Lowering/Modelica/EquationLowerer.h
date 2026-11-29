#ifndef MARCO_CODEGEN_LOWERING_MODELICA_EQUATIONLOWERER_H
#define MARCO_CODEGEN_LOWERING_MODELICA_EQUATIONLOWERER_H

#include "marco/AST/Modelica/AST.h"
#include "marco/Codegen/Lowering/Modelica/BridgeInterface.h"
#include "marco/Codegen/Lowering/Modelica/Lowerer.h"

namespace marco::codegen::lowering::modelica {
class EquationLowerer : public Lowerer {
public:
  explicit EquationLowerer(BridgeInterface *bridge);

  [[nodiscard]] mlir::LogicalResult
  lower(const ast::modelica::Equation &equation) override;

protected:
  using Lowerer::lower;
};
} // namespace marco::codegen::lowering::modelica

#endif // MARCO_CODEGEN_LOWERING_MODELICA_EQUATIONLOWERER_H
