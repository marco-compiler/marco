#ifndef MARCO_CODEGEN_LOWERING_MODELICA_IMPORTCLAUSELOWERER_H
#define MARCO_CODEGEN_LOWERING_MODELICA_IMPORTCLAUSELOWERER_H

#include "marco/AST/Modelica/AST.h"
#include "marco/Codegen/Lowering/Modelica/BridgeInterface.h"
#include "marco/Codegen/Lowering/Modelica/Lowerer.h"

namespace marco::codegen::lowering::modelica {
class ImportClauseLowerer : public Lowerer {
public:
  explicit ImportClauseLowerer(BridgeInterface *bridge);

  [[nodiscard]] mlir::LogicalResult
  lower(const ast::modelica::ImportClause &clause) override;

protected:
  using Lowerer::lower;
};
} // namespace marco::codegen::lowering::modelica

#endif // MARCO_CODEGEN_LOWERING_MODELICA_IMPORTCLAUSELOWERER_H
