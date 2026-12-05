#ifndef MARCO_IMPORT_MODELICA_EQUATIONLOWERER_H
#define MARCO_IMPORT_MODELICA_EQUATIONLOWERER_H

#include "marco/AST/Modelica/AST.h"
#include "marco/Import/Modelica/BridgeInterface.h"
#include "marco/Import/Modelica/Lowerer.h"

namespace marco::import::modelica {
class EquationLowerer : public Lowerer {
public:
  explicit EquationLowerer(BridgeInterface *bridge);

  [[nodiscard]] mlir::LogicalResult
  lower(const ast::modelica::Equation &equation) override;

protected:
  using Lowerer::lower;
};
} // namespace marco::import::modelica

#endif // MARCO_IMPORT_MODELICA_EQUATIONLOWERER_H
