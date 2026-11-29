#ifndef MARCO_CODEGEN_LOWERING_MODELICA_CONNECTEQUATIONLOWERER_H
#define MARCO_CODEGEN_LOWERING_MODELICA_CONNECTEQUATIONLOWERER_H

#include "marco/AST/Modelica/AST.h"
#include "marco/Codegen/Lowering/Modelica/BridgeInterface.h"
#include "marco/Codegen/Lowering/Modelica/Lowerer.h"

namespace marco::codegen::lowering::modelica {
class ConnectEquationLowerer : public Lowerer {
public:
  explicit ConnectEquationLowerer(BridgeInterface *bridge);

  [[nodiscard]] mlir::LogicalResult
  lower(const ast::modelica::ConnectEquation &equation) override;

protected:
  using Lowerer::lower;
};
} // namespace marco::codegen::lowering::modelica

#endif // MARCO_CODEGEN_LOWERING_MODELICA_CONNECTEQUATIONLOWERER_H
