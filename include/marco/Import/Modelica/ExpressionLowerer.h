#ifndef MARCO_IMPORT_MODELICA_EXPRESSIONLOWERER_H
#define MARCO_IMPORT_MODELICA_EXPRESSIONLOWERER_H

#include "marco/AST/Modelica/AST.h"
#include "marco/Import/Modelica/BridgeInterface.h"
#include "marco/Import/Modelica/Lowerer.h"

namespace marco::import::modelica {
class ExpressionLowerer : public Lowerer {
public:
  explicit ExpressionLowerer(BridgeInterface *bridge);

  [[nodiscard]] mlir::FailureOr<llvm::SmallVector<mlir::Value>>
  lower(const ast::modelica::Expression &expression) override;

protected:
  using Lowerer::lower;
};
} // namespace marco::import::modelica

#endif // MARCO_IMPORT_MODELICA_EXPRESSIONLOWERER_H
