#ifndef MARCO_CODEGEN_LOWERING_MODELICA_EXTERNALCLAUSELOWERER_H
#define MARCO_CODEGEN_LOWERING_MODELICA_EXTERNALCLAUSELOWERER_H

#include "marco/AST/Modelica/AST.h"
#include "marco/Codegen/Lowering/Modelica/BridgeInterface.h"
#include "marco/Codegen/Lowering/Modelica/Lowerer.h"

namespace marco::codegen::lowering::modelica {
class ExternalClauseLowerer : public Lowerer {
public:
  explicit ExternalClauseLowerer(BridgeInterface *bridge);

  [[nodiscard]] mlir::LogicalResult
  lower(const ast::modelica::ExternalClause &clause) override;

protected:
  using Lowerer::lower;
};
} // namespace marco::codegen::lowering::modelica

#endif // MARCO_CODEGEN_LOWERING_MODELICA_EXTERNALCLAUSELOWERER_H
