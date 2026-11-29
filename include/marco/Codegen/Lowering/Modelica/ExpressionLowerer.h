#ifndef MARCO_CODEGEN_LOWERING_MODELICA_EXPRESSIONLOWERER_H
#define MARCO_CODEGEN_LOWERING_MODELICA_EXPRESSIONLOWERER_H

#include "marco/AST/Modelica/AST.h"
#include "marco/Codegen/Lowering/Modelica/BridgeInterface.h"
#include "marco/Codegen/Lowering/Modelica/Lowerer.h"

namespace marco::codegen::lowering::modelica {
class ExpressionLowerer : public Lowerer {
public:
  explicit ExpressionLowerer(BridgeInterface *bridge);

  [[nodiscard]] mlir::FailureOr<llvm::SmallVector<mlir::Value>>
  lower(const ast::modelica::Expression &expression) override;

protected:
  using Lowerer::lower;
};
} // namespace marco::codegen::lowering::modelica

#endif // MARCO_CODEGEN_LOWERING_MODELICA_EXPRESSIONLOWERER_H
