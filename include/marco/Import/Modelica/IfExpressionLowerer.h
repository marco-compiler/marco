#ifndef MARCO_IMPORT_MODELICA_IFEXPRESSIONLOWERER_H
#define MARCO_IMPORT_MODELICA_IFEXPRESSIONLOWERER_H

#include "marco/AST/Modelica/AST.h"
#include "marco/Import/Modelica/BridgeInterface.h"
#include "marco/Import/Modelica/Lowerer.h"

namespace marco::import::modelica {
class IfExpressionLowerer : public Lowerer {
public:
  explicit IfExpressionLowerer(BridgeInterface *bridge);

  [[nodiscard]] mlir::FailureOr<mlir::Value>
  lower(const ast::modelica::IfExpression &ifExpression) override;

protected:
  using Lowerer::lower;

private:
  /// Get the type resulting from the combination of the values of the
  /// branches of an if-expression, applying the implicit conversion of
  /// Integer values to Real ones.
  static mlir::Type combineTypes(mlir::Type lhs, mlir::Type rhs);
};
} // namespace marco::import::modelica

#endif // MARCO_IMPORT_MODELICA_IFEXPRESSIONLOWERER_H
