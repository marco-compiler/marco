#include "marco/Codegen/Lowering/Modelica/ExternalClauseLowerer.h"
#include "llvm/ADT/ScopeExit.h"

using namespace ::marco;
using namespace ::marco::ast::modelica;
using namespace ::marco::codegen::lowering::modelica;
using namespace ::mlir::modelica;

namespace marco::codegen::lowering::modelica {
ExternalClauseLowerer::ExternalClauseLowerer(BridgeInterface *bridge)
    : Lowerer(bridge) {}

mlir::LogicalResult ExternalClauseLowerer::lower(const ExternalClause &clause) {
  mlir::Location location = loc(clause);
  auto externalOp = createOp<ExternalOp>(location, 1);

  // The default language is C.
  externalOp.setLanguageAttr(
      builder().getStringAttr(clause.getLanguage().value_or("C")));

  if (auto annotation = getAnnotation(clause.getAnnotation())) {
    externalOp.setAnnotationAttr(annotation);
  }

  if (!clause.hasFunctionCall()) {
    return mlir::success();
  }

  externalOp.setFunctionAttr(builder().getStringAttr(clause.getFunction()));

  llvm::SmallVector<const Expression *> expressions;

  if (const ComponentReference *output = clause.getOutput()) {
    externalOp.setHasOutput(true);
    expressions.push_back(output);
  }

  for (const Child<Expression> &argument : clause.getArguments()) {
    expressions.push_back(argument.get());
  }

  if (expressions.empty()) {
    return mlir::success();
  }

  // The clause is erased if the lowering of its arguments fails.
  auto eraseOnFailure = llvm::make_scope_exit([&]() { externalOp.erase(); });

  {
    mlir::OpBuilder::InsertionGuard guard(builder());
    builder().setInsertionPointToStart(
        &externalOp.getBodyRegion().emplaceBlock());
    llvm::SmallVector<mlir::Value> values;

    for (const Expression *expression : expressions) {
      auto value = lowerExpression(*expression);

      if (mlir::failed(value)) {
        return mlir::failure();
      }

      values.push_back(*value);
    }

    builder().create<YieldOp>(location, values);
  }

  eraseOnFailure.release();
  return mlir::success();
}
} // namespace marco::codegen::lowering::modelica
