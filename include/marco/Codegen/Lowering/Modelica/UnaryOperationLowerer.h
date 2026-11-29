#ifndef MARCO_CODEGEN_LOWERING_MODELICA_UNARYOPERATIONLOWERER_H
#define MARCO_CODEGEN_LOWERING_MODELICA_UNARYOPERATIONLOWERER_H

#include "marco/AST/Modelica/AST.h"
#include "marco/Codegen/Lowering/Modelica/BridgeInterface.h"
#include "marco/Codegen/Lowering/Modelica/Lowerer.h"

namespace marco::codegen::lowering::modelica {
class UnaryOperationLowerer : public Lowerer {
public:
  explicit UnaryOperationLowerer(BridgeInterface *bridge);

  [[nodiscard]] mlir::FailureOr<mlir::Value>
  lower(const ast::modelica::UnaryOperation &operation) override;

protected:
  using Lowerer::lower;
};
} // namespace marco::codegen::lowering::modelica

#endif // MARCO_CODEGEN_LOWERING_MODELICA_UNARYOPERATIONLOWERER_H
