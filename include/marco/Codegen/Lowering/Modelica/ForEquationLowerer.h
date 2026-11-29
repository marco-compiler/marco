#ifndef MARCO_CODEGEN_LOWERING_MODELICA_FOREQUATIONLOWERER_H
#define MARCO_CODEGEN_LOWERING_MODELICA_FOREQUATIONLOWERER_H

#include "marco/AST/Modelica/AST.h"
#include "marco/Codegen/Lowering/Modelica/BridgeInterface.h"
#include "marco/Codegen/Lowering/Modelica/Lowerer.h"

namespace marco::codegen::lowering::modelica {
class ForEquationLowerer : public Lowerer {
public:
  explicit ForEquationLowerer(BridgeInterface *bridge);

  [[nodiscard]] mlir::LogicalResult
  lower(const ast::modelica::ForEquation &equation) override;

protected:
  using Lowerer::lower;

private:
  /// Lower the loop of the index with the given position, nesting the loops
  /// of the following indices into its body. The innermost loop contains the
  /// body of the construct.
  mlir::LogicalResult lowerLoop(const ast::modelica::ForEquation &equation,
                                size_t position, mlir::Location location);
};
} // namespace marco::codegen::lowering::modelica

#endif // MARCO_CODEGEN_LOWERING_MODELICA_FOREQUATIONLOWERER_H
