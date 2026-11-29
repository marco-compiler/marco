#ifndef MARCO_CODEGEN_LOWERING_MODELICA_IFSTATEMENTLOWERER_H
#define MARCO_CODEGEN_LOWERING_MODELICA_IFSTATEMENTLOWERER_H

#include "marco/AST/Modelica/AST.h"
#include "marco/Codegen/Lowering/Modelica/BridgeInterface.h"
#include "marco/Codegen/Lowering/Modelica/Lowerer.h"

namespace marco::codegen::lowering::modelica {
class IfStatementLowerer : public Lowerer {
public:
  explicit IfStatementLowerer(BridgeInterface *bridge);

  [[nodiscard]] mlir::LogicalResult
  lower(const ast::modelica::IfStatement &statement) override;

protected:
  using Lowerer::lower;

private:
  /// Lower the branch with the given index, nesting the following ones into
  /// its else region.
  mlir::LogicalResult lowerBranch(const ast::modelica::IfStatement &statement,
                                  size_t branch, mlir::Location location);
};
} // namespace marco::codegen::lowering::modelica

#endif // MARCO_CODEGEN_LOWERING_MODELICA_IFSTATEMENTLOWERER_H
