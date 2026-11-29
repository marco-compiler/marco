#ifndef MARCO_CODEGEN_LOWERING_MODELICA_FORSTATEMENTLOWERER_H
#define MARCO_CODEGEN_LOWERING_MODELICA_FORSTATEMENTLOWERER_H

#include "marco/AST/Modelica/AST.h"
#include "marco/Codegen/Lowering/Modelica/BridgeInterface.h"
#include "marco/Codegen/Lowering/Modelica/Lowerer.h"

namespace marco::codegen::lowering::modelica {
class ForStatementLowerer : public Lowerer {
public:
  explicit ForStatementLowerer(BridgeInterface *bridge);

  [[nodiscard]] mlir::LogicalResult
  lower(const ast::modelica::ForStatement &statement) override;

protected:
  using Lowerer::lower;

private:
  /// Lower the loop of the index with the given position, nesting the loops
  /// of the following indices into its body. The innermost loop contains the
  /// body of the construct.
  mlir::LogicalResult lowerLoop(const ast::modelica::ForStatement &statement,
                                size_t position, mlir::Location location);
};
} // namespace marco::codegen::lowering::modelica

#endif // MARCO_CODEGEN_LOWERING_MODELICA_FORSTATEMENTLOWERER_H
