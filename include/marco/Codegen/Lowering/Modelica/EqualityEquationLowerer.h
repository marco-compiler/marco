#ifndef MARCO_CODEGEN_LOWERING_MODELICA_EQUALITYEQUATIONLOWERER_H
#define MARCO_CODEGEN_LOWERING_MODELICA_EQUALITYEQUATIONLOWERER_H

#include "marco/AST/Modelica/AST.h"
#include "marco/Codegen/Lowering/Modelica/BridgeInterface.h"
#include "marco/Codegen/Lowering/Modelica/Lowerer.h"

namespace marco::codegen::lowering::modelica {
class EqualityEquationLowerer : public Lowerer {
public:
  explicit EqualityEquationLowerer(BridgeInterface *bridge);

  [[nodiscard]] mlir::LogicalResult
  lower(const ast::modelica::EqualityEquation &equation) override;

protected:
  using Lowerer::lower;

private:
  /// Lower the sides of an equation whose left-hand side may be a list of
  /// outputs, as in `(a, , b) = f(x)`. The outputs omitted in the list are
  /// omitted from the right-hand side values.
  mlir::LogicalResult
  lowerSides(llvm::ArrayRef<const ast::modelica::Expression *> lhs,
             const ast::modelica::Expression &rhs, mlir::Location location,
             llvm::SmallVectorImpl<mlir::Value> &lhsValues,
             llvm::SmallVectorImpl<mlir::Value> &rhsValues);

  /// Get the left-hand side expressions of an equation.
  static llvm::SmallVector<const ast::modelica::Expression *>
  getOutputs(const ast::modelica::Expression &lhs);
};
} // namespace marco::codegen::lowering::modelica

#endif // MARCO_CODEGEN_LOWERING_MODELICA_EQUALITYEQUATIONLOWERER_H
