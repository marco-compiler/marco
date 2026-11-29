#include "marco/Codegen/Lowering/Modelica/StatementLowerer.h"

using namespace ::marco;
using namespace ::marco::ast::modelica;
using namespace ::marco::codegen::lowering::modelica;
using namespace ::mlir::modelica;

namespace marco::codegen::lowering::modelica {
StatementLowerer::StatementLowerer(BridgeInterface *bridge) : Lowerer(bridge) {}

mlir::LogicalResult StatementLowerer::lower(const Statement &statement) {
  if (auto assignment = statement.dyn_cast<AssignmentStatement>()) {
    return lower(*assignment);
  }

  if (auto assignment = statement.dyn_cast<MultipleAssignmentStatement>()) {
    return lower(*assignment);
  }

  if (auto callStatement = statement.dyn_cast<CallStatement>()) {
    return lower(*callStatement);
  }

  if (auto breakStatement = statement.dyn_cast<BreakStatement>()) {
    return lower(*breakStatement);
  }

  if (auto returnStatement = statement.dyn_cast<ReturnStatement>()) {
    return lower(*returnStatement);
  }

  if (auto ifStatement = statement.dyn_cast<IfStatement>()) {
    return lower(*ifStatement);
  }

  if (auto whenStatement = statement.dyn_cast<WhenStatement>()) {
    return lower(*whenStatement);
  }

  if (auto forStatement = statement.dyn_cast<ForStatement>()) {
    return lower(*forStatement);
  }

  if (auto whileStatement = statement.dyn_cast<WhileStatement>()) {
    return lower(*whileStatement);
  }

  return emitError(loc(statement), "unexpected statement");
}
} // namespace marco::codegen::lowering::modelica
