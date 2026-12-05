#ifndef MARCO_IMPORT_MODELICA_CONNECTEQUATIONLOWERER_H
#define MARCO_IMPORT_MODELICA_CONNECTEQUATIONLOWERER_H

#include "marco/AST/Modelica/AST.h"
#include "marco/Import/Modelica/BridgeInterface.h"
#include "marco/Import/Modelica/Lowerer.h"

namespace marco::import::modelica {
class ConnectEquationLowerer : public Lowerer {
public:
  explicit ConnectEquationLowerer(BridgeInterface *bridge);

  [[nodiscard]] mlir::LogicalResult
  lower(const ast::modelica::ConnectEquation &equation) override;

protected:
  using Lowerer::lower;
};
} // namespace marco::import::modelica

#endif // MARCO_IMPORT_MODELICA_CONNECTEQUATIONLOWERER_H
