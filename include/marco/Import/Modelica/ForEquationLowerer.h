#ifndef MARCO_IMPORT_MODELICA_FOREQUATIONLOWERER_H
#define MARCO_IMPORT_MODELICA_FOREQUATIONLOWERER_H

#include "marco/AST/Modelica/AST.h"
#include "marco/Import/Modelica/BridgeInterface.h"
#include "marco/Import/Modelica/Lowerer.h"

namespace marco::import::modelica {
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
} // namespace marco::import::modelica

#endif // MARCO_IMPORT_MODELICA_FOREQUATIONLOWERER_H
