#ifndef MARCO_IMPORT_MODELICA_UNARYOPERATIONLOWERER_H
#define MARCO_IMPORT_MODELICA_UNARYOPERATIONLOWERER_H

#include "marco/AST/Modelica/AST.h"
#include "marco/Import/Modelica/BridgeInterface.h"
#include "marco/Import/Modelica/Lowerer.h"

namespace marco::import::modelica {
class UnaryOperationLowerer : public Lowerer {
public:
  explicit UnaryOperationLowerer(BridgeInterface *bridge);

  [[nodiscard]] mlir::FailureOr<mlir::Value>
  lower(const ast::modelica::UnaryOperation &operation) override;

protected:
  using Lowerer::lower;
};
} // namespace marco::import::modelica

#endif // MARCO_IMPORT_MODELICA_UNARYOPERATIONLOWERER_H
