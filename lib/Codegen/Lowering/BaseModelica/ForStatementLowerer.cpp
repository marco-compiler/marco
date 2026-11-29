#include "marco/Codegen/Lowering/BaseModelica/ForStatementLowerer.h"

using namespace ::marco;
using namespace ::marco::codegen;
using namespace ::mlir::bmodelica;

namespace {
/// Get the value of an Integer literal, possibly negated.
std::optional<int64_t>
getIntegerLiteral(const ast::bmodelica::Expression &expression) {
  if (const auto *operation = expression.dyn_cast<ast::bmodelica::Operation>();
      operation &&
      operation->getOperationKind() == ast::bmodelica::OperationKind::negate) {
    if (auto value = getIntegerLiteral(*operation->getArgument(0))) {
      return -*value;
    }
  }

  if (const auto *constant = expression.dyn_cast<ast::bmodelica::Constant>();
      constant && constant->holds<int64_t>()) {
    return constant->as<int64_t>();
  }

  return std::nullopt;
}
} // namespace

namespace marco::codegen::lowering::bmodelica {
ForStatementLowerer::ForStatementLowerer(BridgeInterface *bridge)
    : Lowerer(bridge) {}

bool ForStatementLowerer::lower(const ast::bmodelica::ForStatement &statement) {
  mlir::Location location = loc(statement.getLocation());
  llvm::SmallVector<mlir::Value> inductionVars;

  // All the induction variables are allocated outside of the loops, not to
  // consume stack at each iteration of the outer ones.
  for (size_t i = 0, e = statement.getNumOfForIndices(); i < e; ++i) {
    inductionVars.push_back(builder().create<ArrayAllocaOp>(
        location, ArrayType::get({}, builder().getIndexType()),
        mlir::ValueRange()));
  }

  return lowerLoop(statement, 0, inductionVars);
}

std::optional<mlir::Value> ForStatementLowerer::lowerRangeValue(
    const ast::bmodelica::Expression &expression) {
  std::optional<mlir::Value> value = lowerSingleValue(expression);

  if (!value) {
    return std::nullopt;
  }

  mlir::Location location = loc(expression.getLocation());
  mlir::Type type = value->getType();

  if (!mlir::isa<BooleanType, IntegerType, mlir::IndexType>(type)) {
    mlir::emitError(location)
        << "for-statements are supported only on Integer ranges, but got a "
           "value of type "
        << type;

    return std::nullopt;
  }

  return builder()
      .create<CastOp>(location, builder().getIndexType(), *value)
      .getResult();
}

bool ForStatementLowerer::lowerLoop(
    const ast::bmodelica::ForStatement &statement, size_t position,
    llvm::ArrayRef<mlir::Value> inductionVars) {
  mlir::Location location = loc(statement.getLocation());
  const ast::bmodelica::ForIndex *forIndex = statement.getForIndex(position);
  const ast::bmodelica::Operation *range = getIterationRange(*forIndex);

  if (!range) {
    return false;
  }

  // The range is 'begin:end' or 'begin:step:end'. It's evaluated only once,
  // before entering the loop, where the previous iterators are visible.
  size_t numOfArguments = range->getNumOfArguments();

  std::optional<mlir::Value> begin = lowerRangeValue(*range->getArgument(0));

  if (!begin) {
    return false;
  }

  // The sign of the step determines the condition, and it may be known only at
  // runtime.
  std::optional<int64_t> stepValue = 1;
  std::optional<mlir::Value> step;

  if (numOfArguments == 3) {
    const ast::bmodelica::Expression *stepExpression = range->getArgument(1);
    stepValue = getIntegerLiteral(*stepExpression);

    if (stepValue && *stepValue == 0) {
      mlir::emitError(loc(stepExpression->getLocation()))
          << "the step of a range can't be zero";

      return false;
    }

    step = lowerRangeValue(*stepExpression);
  } else {
    step = builder()
               .create<ConstantOp>(location, builder().getIndexAttr(1))
               .getResult();
  }

  if (!step) {
    return false;
  }

  std::optional<mlir::Value> end =
      lowerRangeValue(*range->getArgument(numOfArguments - 1));

  if (!end) {
    return false;
  }

  mlir::Value inductionVar = inductionVars[position];
  builder().create<StoreOp>(location, *begin, inductionVar);

  auto forOp = builder().create<ForOp>(location, mlir::ValueRange());
  mlir::OpBuilder::InsertionGuard guard(builder());

  assert(forOp.getConditionRegion().getBlocks().empty());

  mlir::Block *conditionBlock =
      builder().createBlock(&forOp.getConditionRegion());

  assert(forOp.getBodyRegion().getBlocks().empty());
  mlir::Block *bodyBlock = builder().createBlock(&forOp.getBodyRegion());

  assert(forOp.getStepRegion().getBlocks().empty());
  mlir::Block *stepBlock = builder().createBlock(&forOp.getStepRegion());

  {
    // Check the loop condition.
    builder().setInsertionPointToStart(conditionBlock);

    mlir::Value inductionValue =
        builder().create<LoadOp>(location, inductionVar);

    auto booleanType = BooleanType::get(builder().getContext());
    mlir::Value condition;

    if (stepValue && *stepValue > 0) {
      condition =
          builder().create<LteOp>(location, booleanType, inductionValue, *end);
    } else if (stepValue) {
      condition =
          builder().create<GteOp>(location, booleanType, inductionValue, *end);
    } else {
      // A null step results in no iterations.
      mlir::Value zero =
          builder().create<ConstantOp>(location, builder().getIndexAttr(0));

      mlir::Value increasing = builder().create<AndOp>(
          location, builder().create<GtOp>(location, booleanType, *step, zero),
          builder().create<LteOp>(location, booleanType, inductionValue, *end));

      mlir::Value decreasing = builder().create<AndOp>(
          location, builder().create<LtOp>(location, booleanType, *step, zero),
          builder().create<GteOp>(location, booleanType, inductionValue, *end));

      condition = builder().create<OrOp>(location, increasing, decreasing);
    }

    builder().create<ConditionOp>(location, condition);
  }

  {
    // Body.
    ScopedSymbolTable::Scope scope(getScopedSymbolTable());

    builder().setInsertionPointToStart(bodyBlock);

    mlir::Value inductionValue =
        builder().create<LoadOp>(location, inductionVar);

    insertVariable(forIndex->getName(),
                   Reference::ssa(builder(), inductionValue));

    if (position + 1 < inductionVars.size()) {
      if (!lowerLoop(statement, position + 1, inductionVars)) {
        return false;
      }
    } else {
      for (size_t i = 0, e = statement.getNumOfStatements(); i < e; ++i) {
        if (!lower(*statement.getStatement(i))) {
          return false;
        }
      }
    }

    eraseUnreachableOps(*bodyBlock);

    if (bodyBlock->empty() ||
        !bodyBlock->back().hasTrait<mlir::OpTrait::IsTerminator>()) {
      builder().setInsertionPointToEnd(bodyBlock);
      builder().create<YieldOp>(location);
    }
  }

  {
    // Step.
    builder().setInsertionPointToStart(stepBlock);

    mlir::Value inductionValue =
        builder().create<LoadOp>(location, inductionVar);

    mlir::Value incremented = builder().create<AddOp>(
        location, builder().getIndexType(), inductionValue, *step);

    builder().create<StoreOp>(location, incremented, inductionVar);
    builder().create<YieldOp>(location);
  }

  return true;
}
} // namespace marco::codegen::lowering::bmodelica
