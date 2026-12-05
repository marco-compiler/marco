#ifndef MARCO_IMPORT_MODELICA_BINARYOPERATIONLOWERER_H
#define MARCO_IMPORT_MODELICA_BINARYOPERATIONLOWERER_H

#include "marco/AST/Modelica/AST.h"
#include "marco/Import/Modelica/BridgeInterface.h"
#include "marco/Import/Modelica/Lowerer.h"

namespace marco::import::modelica {
class BinaryOperationLowerer : public Lowerer {
public:
  explicit BinaryOperationLowerer(BridgeInterface *bridge);

  [[nodiscard]] mlir::FailureOr<mlir::Value>
  lower(const ast::modelica::BinaryOperation &operation) override;

protected:
  using Lowerer::lower;
};
} // namespace marco::import::modelica

#endif // MARCO_IMPORT_MODELICA_BINARYOPERATIONLOWERER_H
