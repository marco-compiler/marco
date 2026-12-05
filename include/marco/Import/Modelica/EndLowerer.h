#ifndef MARCO_IMPORT_MODELICA_ENDLOWERER_H
#define MARCO_IMPORT_MODELICA_ENDLOWERER_H

#include "marco/AST/Modelica/AST.h"
#include "marco/Import/Modelica/BridgeInterface.h"
#include "marco/Import/Modelica/Lowerer.h"

namespace marco::import::modelica {
class EndLowerer : public Lowerer {
public:
  explicit EndLowerer(BridgeInterface *bridge);

  [[nodiscard]] mlir::FailureOr<mlir::Value>
  lower(const ast::modelica::End &end) override;

protected:
  using Lowerer::lower;
};
} // namespace marco::import::modelica

#endif // MARCO_IMPORT_MODELICA_ENDLOWERER_H
