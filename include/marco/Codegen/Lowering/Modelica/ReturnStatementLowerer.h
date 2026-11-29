#ifndef MARCO_CODEGEN_LOWERING_MODELICA_RETURNSTATEMENTLOWERER_H
#define MARCO_CODEGEN_LOWERING_MODELICA_RETURNSTATEMENTLOWERER_H

#include "marco/AST/Modelica/AST.h"
#include "marco/Codegen/Lowering/Modelica/BridgeInterface.h"
#include "marco/Codegen/Lowering/Modelica/Lowerer.h"

namespace marco::codegen::lowering::modelica {
class ReturnStatementLowerer : public Lowerer {
public:
  explicit ReturnStatementLowerer(BridgeInterface *bridge);

  [[nodiscard]] mlir::LogicalResult
  lower(const ast::modelica::ReturnStatement &statement) override;

protected:
  using Lowerer::lower;
};
} // namespace marco::codegen::lowering::modelica

#endif // MARCO_CODEGEN_LOWERING_MODELICA_RETURNSTATEMENTLOWERER_H
