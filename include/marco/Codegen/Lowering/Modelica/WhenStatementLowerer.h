#ifndef MARCO_CODEGEN_LOWERING_MODELICA_WHENSTATEMENTLOWERER_H
#define MARCO_CODEGEN_LOWERING_MODELICA_WHENSTATEMENTLOWERER_H

#include "marco/AST/Modelica/AST.h"
#include "marco/Codegen/Lowering/Modelica/BridgeInterface.h"
#include "marco/Codegen/Lowering/Modelica/Lowerer.h"

namespace marco::codegen::lowering::modelica {
class WhenStatementLowerer : public Lowerer {
public:
  explicit WhenStatementLowerer(BridgeInterface *bridge);

  [[nodiscard]] mlir::LogicalResult
  lower(const ast::modelica::WhenStatement &statement) override;

protected:
  using Lowerer::lower;

private:
  /// Lower the branch with the given index, nesting the following ones into
  /// its elsewhen region.
  mlir::LogicalResult lowerBranch(const ast::modelica::WhenStatement &statement,
                                  size_t branch, mlir::Location location);
};
} // namespace marco::codegen::lowering::modelica

#endif // MARCO_CODEGEN_LOWERING_MODELICA_WHENSTATEMENTLOWERER_H
