#ifndef MARCO_CODEGEN_LOWERING_MODELICA_IFEQUATIONLOWERER_H
#define MARCO_CODEGEN_LOWERING_MODELICA_IFEQUATIONLOWERER_H

#include "marco/AST/Modelica/AST.h"
#include "marco/Codegen/Lowering/Modelica/BridgeInterface.h"
#include "marco/Codegen/Lowering/Modelica/Lowerer.h"

namespace marco::codegen::lowering::modelica {
class IfEquationLowerer : public Lowerer {
public:
  explicit IfEquationLowerer(BridgeInterface *bridge);

  [[nodiscard]] mlir::LogicalResult
  lower(const ast::modelica::IfEquation &equation) override;

protected:
  using Lowerer::lower;

private:
  /// Lower the branch with the given index, nesting the following ones into
  /// its else region.
  mlir::LogicalResult lowerBranch(const ast::modelica::IfEquation &equation,
                                  size_t branch, mlir::Location location);
};
} // namespace marco::codegen::lowering::modelica

#endif // MARCO_CODEGEN_LOWERING_MODELICA_IFEQUATIONLOWERER_H
