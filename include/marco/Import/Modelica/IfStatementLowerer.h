#ifndef MARCO_IMPORT_MODELICA_IFSTATEMENTLOWERER_H
#define MARCO_IMPORT_MODELICA_IFSTATEMENTLOWERER_H

#include "marco/AST/Modelica/AST.h"
#include "marco/Import/Modelica/BridgeInterface.h"
#include "marco/Import/Modelica/Lowerer.h"

namespace marco::import::modelica {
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
} // namespace marco::import::modelica

#endif // MARCO_IMPORT_MODELICA_IFSTATEMENTLOWERER_H
