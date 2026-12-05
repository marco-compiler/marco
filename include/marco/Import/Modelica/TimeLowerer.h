#ifndef MARCO_IMPORT_MODELICA_TIMELOWERER_H
#define MARCO_IMPORT_MODELICA_TIMELOWERER_H

#include "marco/AST/Modelica/AST.h"
#include "marco/Import/Modelica/BridgeInterface.h"
#include "marco/Import/Modelica/Lowerer.h"

namespace marco::import::modelica {
class TimeLowerer : public Lowerer {
public:
  explicit TimeLowerer(BridgeInterface *bridge);

  [[nodiscard]] mlir::FailureOr<mlir::Value>
  lower(const ast::modelica::Time &time) override;

protected:
  using Lowerer::lower;
};
} // namespace marco::import::modelica

#endif // MARCO_IMPORT_MODELICA_TIMELOWERER_H
