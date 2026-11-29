#ifndef MARCO_CODEGEN_LOWERING_MODELICA_ASSIGNMENTSTATEMENTLOWERER_H
#define MARCO_CODEGEN_LOWERING_MODELICA_ASSIGNMENTSTATEMENTLOWERER_H

#include "marco/AST/Modelica/AST.h"
#include "marco/Codegen/Lowering/Modelica/BridgeInterface.h"
#include "marco/Codegen/Lowering/Modelica/Lowerer.h"

namespace marco::codegen::lowering::modelica {
class AssignmentStatementLowerer : public Lowerer {
public:
  explicit AssignmentStatementLowerer(BridgeInterface *bridge);

  [[nodiscard]] mlir::LogicalResult
  lower(const ast::modelica::AssignmentStatement &statement) override;

  [[nodiscard]] mlir::LogicalResult
  lower(const ast::modelica::MultipleAssignmentStatement &statement) override;

protected:
  using Lowerer::lower;

private:
  /// Lower the sides of an assignment whose left-hand side may be a list of
  /// outputs, as in `(a, , b) := f(x)`. The outputs omitted in the list are
  /// omitted from the right-hand side values.
  mlir::LogicalResult
  lowerSides(llvm::ArrayRef<const ast::modelica::Expression *> lhs,
             const ast::modelica::Expression &rhs, mlir::Location location,
             llvm::SmallVectorImpl<mlir::Value> &lhsValues,
             llvm::SmallVectorImpl<mlir::Value> &rhsValues);

  /// Lower an assignment whose destinations may be a list of outputs.
  mlir::LogicalResult lowerAssignment(
      llvm::ArrayRef<const ast::modelica::Expression *> destinations,
      const ast::modelica::Expression &value, mlir::Location location);
};
} // namespace marco::codegen::lowering::modelica

#endif // MARCO_CODEGEN_LOWERING_MODELICA_ASSIGNMENTSTATEMENTLOWERER_H
