#ifndef MARCO_CODEGEN_LOWERING_MODELICA_BREAKSTATEMENTLOWERER_H
#define MARCO_CODEGEN_LOWERING_MODELICA_BREAKSTATEMENTLOWERER_H

#include "marco/AST/Modelica/AST.h"
#include "marco/Codegen/Lowering/Modelica/BridgeInterface.h"
#include "marco/Codegen/Lowering/Modelica/Lowerer.h"

namespace marco::codegen::lowering::modelica {
class BreakStatementLowerer : public Lowerer {
public:
  explicit BreakStatementLowerer(BridgeInterface *bridge);

  [[nodiscard]] mlir::LogicalResult
  lower(const ast::modelica::BreakStatement &statement) override;

protected:
  using Lowerer::lower;
};
} // namespace marco::codegen::lowering::modelica

#endif // MARCO_CODEGEN_LOWERING_MODELICA_BREAKSTATEMENTLOWERER_H
