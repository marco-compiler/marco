#ifndef MARCO_IMPORT_MODELICA_WHENSTATEMENTLOWERER_H
#define MARCO_IMPORT_MODELICA_WHENSTATEMENTLOWERER_H

#include "marco/AST/Modelica/AST.h"
#include "marco/Import/Modelica/BridgeInterface.h"
#include "marco/Import/Modelica/Lowerer.h"

namespace marco::import::modelica {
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
} // namespace marco::import::modelica

#endif // MARCO_IMPORT_MODELICA_WHENSTATEMENTLOWERER_H
