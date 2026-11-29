#ifndef MARCO_CODEGEN_LOWERING_MODELICA_STATEMENTLOWERER_H
#define MARCO_CODEGEN_LOWERING_MODELICA_STATEMENTLOWERER_H

#include "marco/AST/Modelica/AST.h"
#include "marco/Codegen/Lowering/Modelica/BridgeInterface.h"
#include "marco/Codegen/Lowering/Modelica/Lowerer.h"

namespace marco::codegen::lowering::modelica {
class StatementLowerer : public Lowerer {
public:
  explicit StatementLowerer(BridgeInterface *bridge);

  [[nodiscard]] mlir::LogicalResult
  lower(const ast::modelica::Statement &statement) override;

protected:
  using Lowerer::lower;
};
} // namespace marco::codegen::lowering::modelica

#endif // MARCO_CODEGEN_LOWERING_MODELICA_STATEMENTLOWERER_H
