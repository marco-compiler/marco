#ifndef MARCO_CODEGEN_LOWERING_MODELICA_EXTENDSCLAUSELOWERER_H
#define MARCO_CODEGEN_LOWERING_MODELICA_EXTENDSCLAUSELOWERER_H

#include "marco/AST/Modelica/AST.h"
#include "marco/Codegen/Lowering/Modelica/BridgeInterface.h"
#include "marco/Codegen/Lowering/Modelica/Lowerer.h"

namespace marco::codegen::lowering::modelica {
class ExtendsClauseLowerer : public Lowerer {
public:
  explicit ExtendsClauseLowerer(BridgeInterface *bridge);

  [[nodiscard]] mlir::LogicalResult
  lower(const ast::modelica::ExtendsClause &clause) override;

protected:
  using Lowerer::lower;
};
} // namespace marco::codegen::lowering::modelica

#endif // MARCO_CODEGEN_LOWERING_MODELICA_EXTENDSCLAUSELOWERER_H
