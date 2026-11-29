#include "marco/Codegen/Lowering/BaseModelica/OperationLowerer.h"

using namespace ::marco;
using namespace ::marco::codegen::lowering;
using namespace ::mlir::bmodelica;

namespace marco::codegen::lowering::bmodelica {
OperationLowerer::OperationLowerer(BridgeInterface *bridge) : Lowerer(bridge) {}

std::optional<Results>
OperationLowerer::lower(const ast::bmodelica::Operation &operation) {
  auto lowererFn = [](ast::bmodelica::OperationKind kind)
      -> OperationLowerer::LoweringFunction {
    switch (kind) {
    case ast::bmodelica::OperationKind::negate:
      return &OperationLowerer::negate;

    case ast::bmodelica::OperationKind::add:
      return &OperationLowerer::add;

    case ast::bmodelica::OperationKind::addEW:
      return &OperationLowerer::addEW;

    case ast::bmodelica::OperationKind::subtract:
      return &OperationLowerer::subtract;

    case ast::bmodelica::OperationKind::subtractEW:
      return &OperationLowerer::subtractEW;

    case ast::bmodelica::OperationKind::multiply:
      return &OperationLowerer::multiply;

    case ast::bmodelica::OperationKind::multiplyEW:
      return &OperationLowerer::multiplyEW;

    case ast::bmodelica::OperationKind::divide:
      return &OperationLowerer::divide;

    case ast::bmodelica::OperationKind::divideEW:
      return &OperationLowerer::divideEW;

    case ast::bmodelica::OperationKind::ifelse:
      return &OperationLowerer::ifElse;

    case ast::bmodelica::OperationKind::greater:
      return &OperationLowerer::greater;

    case ast::bmodelica::OperationKind::greaterEqual:
      return &OperationLowerer::greaterOrEqual;

    case ast::bmodelica::OperationKind::equal:
      return &OperationLowerer::equal;

    case ast::bmodelica::OperationKind::different:
      return &OperationLowerer::notEqual;

    case ast::bmodelica::OperationKind::lessEqual:
      return &OperationLowerer::lessOrEqual;

    case ast::bmodelica::OperationKind::less:
      return &OperationLowerer::less;

    case ast::bmodelica::OperationKind::land:
      return &OperationLowerer::logicalAnd;

    case ast::bmodelica::OperationKind::lnot:
      return &OperationLowerer::logicalNot;

    case ast::bmodelica::OperationKind::lor:
      return &OperationLowerer::logicalOr;

    case ast::bmodelica::OperationKind::subscription:
      return &OperationLowerer::subscription;

    case ast::bmodelica::OperationKind::powerOf:
      return &OperationLowerer::powerOf;

    case ast::bmodelica::OperationKind::powerOfEW:
      return &OperationLowerer::powerOfEW;

    case ast::bmodelica::OperationKind::range:
      return &OperationLowerer::range;

    default:
      return nullptr;
    }
  };

  auto lowerer = lowererFn(operation.getOperationKind());
  assert(lowerer != nullptr && "Unknown operation type");
  return lowerer(*this, operation);
}

std::optional<mlir::Value>
OperationLowerer::lowerArg(const ast::bmodelica::Expression &expression) {
  return lowerSingleValue(expression);
}

template <typename OpTy>
std::optional<Results>
OperationLowerer::foldLeft(const ast::bmodelica::Operation &operation,
                           llvm::StringRef name) {
  mlir::Location location = loc(operation.getLocation());

  llvm::SmallVector<mlir::Value, 2> args;

  if (!lowerArgs(operation, args)) {
    return std::nullopt;
  }

  assert(args.size() >= 2);

  mlir::Value result = args[0];

  for (size_t i = 1, e = args.size(); i < e; ++i) {
    if (!verifyResultTypeInferable<OpTy>(location, {result, args[i]}, name)) {
      return std::nullopt;
    }

    result = builder().create<OpTy>(location, result, args[i]);
  }

  return Reference::ssa(builder(), result);
}

bool OperationLowerer::lowerArgs(const ast::bmodelica::Operation &operation,
                                 llvm::SmallVectorImpl<mlir::Value> &args) {
  for (size_t i = 0, e = operation.getNumOfArguments(); i < e; ++i) {
    auto arg = lowerArg(*operation.getArgument(i));
    if (!arg) {
      return false;
    }
    args.push_back(*arg);
  }
  return true;
}

std::optional<Results>
OperationLowerer::negate(const ast::bmodelica::Operation &operation) {
  mlir::Location location = loc(operation.getLocation());

  llvm::SmallVector<mlir::Value, 1> args;
  if (!lowerArgs(operation, args)) {
    return std::nullopt;
  }
  assert(args.size() == 1);

  if (!verifyResultTypeInferable<NegateOp>(location, args, "-")) {
    return std::nullopt;
  }

  mlir::Value result = builder().create<NegateOp>(location, args[0]);
  return Reference::ssa(builder(), result);
}

std::optional<Results>
OperationLowerer::add(const ast::bmodelica::Operation &operation) {
  return foldLeft<AddOp>(operation, "+");
}

std::optional<Results>
OperationLowerer::addEW(const ast::bmodelica::Operation &operation) {
  mlir::Location location = loc(operation.getLocation());

  llvm::SmallVector<mlir::Value, 2> args;
  if (!lowerArgs(operation, args)) {
    return std::nullopt;
  }
  assert(args.size() == 2);

  if (!verifyResultTypeInferable<AddEWOp>(location, args, ".+")) {
    return std::nullopt;
  }

  mlir::Value result = builder().create<AddEWOp>(location, args[0], args[1]);
  return Reference::ssa(builder(), result);
}

std::optional<Results>
OperationLowerer::subtract(const ast::bmodelica::Operation &operation) {
  mlir::Location location = loc(operation.getLocation());

  llvm::SmallVector<mlir::Value, 2> args;
  if (!lowerArgs(operation, args)) {
    return std::nullopt;
  }
  assert(args.size() == 2);

  if (!verifyResultTypeInferable<SubOp>(location, args, "-")) {
    return std::nullopt;
  }

  mlir::Value result = builder().create<SubOp>(location, args[0], args[1]);
  return Reference::ssa(builder(), result);
}

std::optional<Results>
OperationLowerer::subtractEW(const ast::bmodelica::Operation &operation) {
  mlir::Location location = loc(operation.getLocation());

  llvm::SmallVector<mlir::Value, 2> args;
  if (!lowerArgs(operation, args)) {
    return std::nullopt;
  }
  assert(args.size() == 2);

  if (!verifyResultTypeInferable<SubEWOp>(location, args, ".-")) {
    return std::nullopt;
  }

  mlir::Value result = builder().create<SubEWOp>(location, args[0], args[1]);
  return Reference::ssa(builder(), result);
}

std::optional<Results>
OperationLowerer::multiply(const ast::bmodelica::Operation &operation) {
  return foldLeft<MulOp>(operation, "*");
}

std::optional<Results>
OperationLowerer::multiplyEW(const ast::bmodelica::Operation &operation) {
  mlir::Location location = loc(operation.getLocation());

  llvm::SmallVector<mlir::Value, 2> args;
  if (!lowerArgs(operation, args)) {
    return std::nullopt;
  }
  assert(args.size() == 2);

  if (!verifyResultTypeInferable<MulEWOp>(location, args, ".*")) {
    return std::nullopt;
  }

  mlir::Value result = builder().create<MulEWOp>(location, args[0], args[1]);
  return Reference::ssa(builder(), result);
}

std::optional<Results>
OperationLowerer::divide(const ast::bmodelica::Operation &operation) {
  mlir::Location location = loc(operation.getLocation());

  llvm::SmallVector<mlir::Value, 2> args;
  if (!lowerArgs(operation, args)) {
    return std::nullopt;
  }
  assert(args.size() == 2);

  if (!verifyResultTypeInferable<DivOp>(location, args, "/")) {
    return std::nullopt;
  }

  mlir::Value result = builder().create<DivOp>(location, args[0], args[1]);
  return Reference::ssa(builder(), result);
}

std::optional<Results>
OperationLowerer::divideEW(const ast::bmodelica::Operation &operation) {
  mlir::Location location = loc(operation.getLocation());

  llvm::SmallVector<mlir::Value, 2> args;
  if (!lowerArgs(operation, args)) {
    return std::nullopt;
  }
  assert(args.size() == 2);

  if (!verifyResultTypeInferable<DivEWOp>(location, args, "./")) {
    return std::nullopt;
  }

  mlir::Value result = builder().create<DivEWOp>(location, args[0], args[1]);
  return Reference::ssa(builder(), result);
}

std::optional<Results>
OperationLowerer::ifElse(const ast::bmodelica::Operation &operation) {
  mlir::Location location = loc(operation.getLocation());

  std::optional<mlir::Value> condition = lowerArg(*operation.getArgument(0));
  if (!condition) {
    return std::nullopt;
  }

  mlir::Location trueExpressionsLoc =
      loc(operation.getArgument(1)->getLocation());

  mlir::Location falseExpressionsLoc =
      loc(operation.getArgument(2)->getLocation());

  std::optional<Results> trueExpressions = lower(*operation.getArgument(1));
  if (!trueExpressions) {
    return std::nullopt;
  }
  std::optional<Results> falseExpressions = lower(*operation.getArgument(2));
  if (!falseExpressions) {
    return std::nullopt;
  }

  if (trueExpressions->size() != falseExpressions->size()) {
    mlir::emitError(location)
        << "the branches of an if-expression have different numbers of values ("
        << trueExpressions->size() << " and " << falseExpressions->size()
        << ")";

    return std::nullopt;
  }

  llvm::SmallVector<mlir::Value, 3> args;

  std::vector<mlir::Value> trueValues;
  std::vector<mlir::Value> falseValues;

  for (const auto &[trueExpression, falseExpression] :
       llvm::zip(*trueExpressions, *falseExpressions)) {
    mlir::Value trueValue = trueExpression.get(trueExpressionsLoc);
    mlir::Value falseValue = falseExpression.get(falseExpressionsLoc);

    trueValues.push_back(trueValue);
    falseValues.push_back(falseValue);

    args.clear();
    args.push_back(trueValue);
    args.push_back(falseValue);
  }

  llvm::SmallVector<mlir::Value> selectOperands{*condition};
  llvm::append_range(selectOperands, trueValues);
  llvm::append_range(selectOperands, falseValues);
  llvm::SmallVector<mlir::Type> resultTypes;

  // Values of the same type, such as records, don't need to be numeric.
  bool validTypes =
      llvm::all_of(llvm::zip(trueValues, falseValues), [&](auto values) {
        auto [trueValue, falseValue] = values;

        return trueValue.getType() == falseValue.getType() ||
               areNumeric({trueValue, falseValue});
      });

  if (!validTypes || mlir::failed(SelectOp::inferReturnTypes(
                         builder().getContext(), location, selectOperands,
                         mlir::DictionaryAttr::get(builder().getContext()),
                         nullptr, {}, resultTypes))) {
    emitOperandTypesError(location, selectOperands, "if");
    return std::nullopt;
  }

  auto selectOp =
      builder().create<SelectOp>(location, *condition, trueValues, falseValues);

  std::vector<Reference> results;

  for (const auto &result : selectOp.getResults()) {
    results.push_back(Reference::ssa(builder(), result));
  }

  return Results({results.begin(), results.end()});
}

std::optional<Results>
OperationLowerer::greater(const ast::bmodelica::Operation &operation) {
  mlir::Location location = loc(operation.getLocation());

  llvm::SmallVector<mlir::Value, 2> args;
  if (!lowerArgs(operation, args)) {
    return std::nullopt;
  }
  assert(args.size() == 2);

  if (!verifyResultTypeInferable<GtOp>(location, args, ">")) {
    return std::nullopt;
  }

  mlir::Value result = builder().create<GtOp>(location, args[0], args[1]);
  return Reference::ssa(builder(), result);
}

std::optional<Results>
OperationLowerer::greaterOrEqual(const ast::bmodelica::Operation &operation) {
  mlir::Location location = loc(operation.getLocation());

  llvm::SmallVector<mlir::Value, 2> args;
  if (!lowerArgs(operation, args)) {
    return std::nullopt;
  }
  assert(args.size() == 2);

  if (!verifyResultTypeInferable<GteOp>(location, args, ">=")) {
    return std::nullopt;
  }

  mlir::Value result = builder().create<GteOp>(location, args[0], args[1]);
  return Reference::ssa(builder(), result);
}

std::optional<Results>
OperationLowerer::equal(const ast::bmodelica::Operation &operation) {
  mlir::Location location = loc(operation.getLocation());

  llvm::SmallVector<mlir::Value, 2> args;
  if (!lowerArgs(operation, args)) {
    return std::nullopt;
  }
  assert(args.size() == 2);

  if (!verifyResultTypeInferable<EqOp>(location, args, "==")) {
    return std::nullopt;
  }

  mlir::Value result = builder().create<EqOp>(location, args[0], args[1]);
  return Reference::ssa(builder(), result);
}

std::optional<Results>
OperationLowerer::notEqual(const ast::bmodelica::Operation &operation) {
  mlir::Location location = loc(operation.getLocation());

  llvm::SmallVector<mlir::Value, 2> args;
  if (!lowerArgs(operation, args)) {
    return std::nullopt;
  }
  assert(args.size() == 2);

  if (!verifyResultTypeInferable<NotEqOp>(location, args, "<>")) {
    return std::nullopt;
  }

  mlir::Value result = builder().create<NotEqOp>(location, args[0], args[1]);
  return Reference::ssa(builder(), result);
}

std::optional<Results>
OperationLowerer::lessOrEqual(const ast::bmodelica::Operation &operation) {
  mlir::Location location = loc(operation.getLocation());

  llvm::SmallVector<mlir::Value, 2> args;
  if (!lowerArgs(operation, args)) {
    return std::nullopt;
  }
  assert(args.size() == 2);

  if (!verifyResultTypeInferable<LteOp>(location, args, "<=")) {
    return std::nullopt;
  }

  mlir::Value result = builder().create<LteOp>(location, args[0], args[1]);
  return Reference::ssa(builder(), result);
}

std::optional<Results>
OperationLowerer::less(const ast::bmodelica::Operation &operation) {
  mlir::Location location = loc(operation.getLocation());

  llvm::SmallVector<mlir::Value, 2> args;
  if (!lowerArgs(operation, args)) {
    return std::nullopt;
  }
  assert(args.size() == 2);

  if (!verifyResultTypeInferable<LtOp>(location, args, "<")) {
    return std::nullopt;
  }

  mlir::Value result = builder().create<LtOp>(location, args[0], args[1]);
  return Reference::ssa(builder(), result);
}

std::optional<Results>
OperationLowerer::logicalAnd(const ast::bmodelica::Operation &operation) {
  return foldLeft<AndOp>(operation, "and");
}

std::optional<Results>
OperationLowerer::logicalNot(const ast::bmodelica::Operation &operation) {
  mlir::Location location = loc(operation.getLocation());

  llvm::SmallVector<mlir::Value, 2> args;
  if (!lowerArgs(operation, args)) {
    return std::nullopt;
  }
  assert(args.size() == 1);

  if (!verifyResultTypeInferable<NotOp>(location, args, "not")) {
    return std::nullopt;
  }

  mlir::Value result = builder().create<NotOp>(location, args[0]);
  return Reference::ssa(builder(), result);
}

std::optional<Results>
OperationLowerer::logicalOr(const ast::bmodelica::Operation &operation) {
  return foldLeft<OrOp>(operation, "or");
}

std::optional<Results>
OperationLowerer::subscription(const ast::bmodelica::Operation &operation) {
  mlir::Location location = loc(operation.getLocation());
  llvm::SmallVector<mlir::Value, 4> args;

  if (!lowerArgs(operation, args)) {
    return std::nullopt;
  }

  assert(!args.empty());
  mlir::Value array = args[0];

  if (!verifyCanBeSubscripted(location, array, args.size() - 1)) {
    return std::nullopt;
  }

  llvm::SmallVector<mlir::Value> indices;

  for (size_t i = 1, e = args.size(); i < e; ++i) {
    indices.push_back(args[i]);
  }

  mlir::Value result = builder().create<TensorViewOp>(location, array, indices);
  return Reference::tensor(builder(), result);
}

std::optional<Results>
OperationLowerer::powerOf(const ast::bmodelica::Operation &operation) {
  mlir::Location location = loc(operation.getLocation());

  llvm::SmallVector<mlir::Value, 2> args;
  if (!lowerArgs(operation, args)) {
    return std::nullopt;
  }
  assert(args.size() == 2);

  if (!verifyResultTypeInferable<PowOp>(location, args, "^")) {
    return std::nullopt;
  }

  mlir::Value result = builder().create<PowOp>(location, args[0], args[1]);
  return Reference::ssa(builder(), result);
}

std::optional<Results>
OperationLowerer::powerOfEW(const ast::bmodelica::Operation &operation) {
  mlir::Location location = loc(operation.getLocation());

  llvm::SmallVector<mlir::Value, 2> args;
  if (!lowerArgs(operation, args)) {
    return std::nullopt;
  }
  assert(args.size() == 2);

  if (!verifyResultTypeInferable<PowEWOp>(location, args, ".^")) {
    return std::nullopt;
  }

  mlir::Value result = builder().create<PowEWOp>(location, args[0], args[1]);
  return Reference::ssa(builder(), result);
}

std::optional<Results>
OperationLowerer::range(const ast::bmodelica::Operation &operation) {
  mlir::Location location = loc(operation.getLocation());

  llvm::SmallVector<mlir::Value, 3> args;
  if (!lowerArgs(operation, args)) {
    return std::nullopt;
  }
  assert(args.size() == 2 || args.size() == 3);

  if (args.size() == 2) {
    args.push_back(args[1]);

    mlir::Value step =
        builder().create<ConstantOp>(location, builder().getIndexAttr(1));

    args[1] = step;
  }

  if (!verifyResultTypeInferable<RangeBoundedOp>(
          location, {args[0], args[2], args[1]}, ":")) {
    return std::nullopt;
  }

  mlir::Value result =
      builder().create<RangeBoundedOp>(location, args[0], args[2], args[1]);

  return Reference::ssa(builder(), result);
}
} // namespace marco::codegen::lowering::bmodelica
