#ifndef MARCO_CODEGEN_LOWERING_MODELICA_BINARYOPERATIONLOWERER_H
#define MARCO_CODEGEN_LOWERING_MODELICA_BINARYOPERATIONLOWERER_H

#include "marco/AST/Modelica/AST.h"
#include "marco/Codegen/Lowering/Modelica/BridgeInterface.h"
#include "marco/Codegen/Lowering/Modelica/Lowerer.h"

namespace marco::codegen::lowering::modelica {
class BinaryOperationLowerer : public Lowerer {
public:
  explicit BinaryOperationLowerer(BridgeInterface *bridge);

  [[nodiscard]] mlir::FailureOr<mlir::Value>
  lower(const ast::modelica::BinaryOperation &operation) override;

protected:
  using Lowerer::lower;
};
} // namespace marco::codegen::lowering::modelica

#endif // MARCO_CODEGEN_LOWERING_MODELICA_BINARYOPERATIONLOWERER_H
