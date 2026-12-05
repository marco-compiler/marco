#include "marco/Import/Modelica/BuiltinCallLowerer.h"
#include "llvm/ADT/StringSwitch.h"

using namespace ::marco;
using namespace ::marco::ast::modelica;
using namespace ::marco::import::modelica;
using namespace ::mlir::modelica;

namespace marco::import::modelica {
BuiltinCallLowerer::BuiltinCallLowerer(BridgeInterface *bridge)
    : Lowerer(bridge) {}

namespace {
/// Tag used to pass operation types to generic lambdas.
template <typename T>
struct TypeTag {
  using type = T;
};
} // namespace

mlir::FailureOr<mlir::Value> BuiltinCallLowerer::lowerIteratorExpression(
    const Call &call,
    llvm::function_ref<mlir::Operation *(llvm::ArrayRef<mlir::Value> ranges)>
        createOp,
    llvm::function_ref<mlir::Type(llvm::ArrayRef<mlir::Value> ranges,
                                  mlir::Type yieldedType)>
        getResultType) {
  mlir::Location location = loc(call);

  if (call.getArguments().size() != 1 || !call.getNamedArguments().empty()) {
    return emitError(location, "iterator expressions require exactly one "
                               "expression");
  }

  llvm::SmallVector<mlir::Value> ranges;

  for (const Child<ForIndex> &iterator : call.getIterators()) {
    if (!iterator->getRange()) {
      return emitError(loc(*iterator),
                       "implicit iteration ranges are not supported "
                       "yet");
    }

    auto range = lowerExpression(*iterator->getRange());

    if (mlir::failed(range)) {
      return mlir::failure();
    }

    auto rangeType = mlir::dyn_cast<mlir::RankedTensorType>(range->getType());

    if (!rangeType || rangeType.getRank() != 1) {
      return emitError(loc(*iterator),
                       "the range of an iterator must be a vector");
    }

    ranges.push_back(*range);
  }

  mlir::Operation *op = createOp(ranges);
  mlir::Block *body = &op->getRegion(0).emplaceBlock();

  for (auto [iterator, range] : llvm::zip(call.getIterators(), ranges)) {
    mlir::Value argument = body->addArgument(
        mlir::cast<mlir::RankedTensorType>(range.getType()).getElementType(),
        loc(*iterator));

    pushIterator(iterator->getName(), argument);
  }

  mlir::FailureOr<mlir::Value> value;

  {
    mlir::OpBuilder::InsertionGuard guard(builder());
    builder().setInsertionPointToStart(body);
    value = lowerExpression(*call.getArguments()[0]);

    if (mlir::succeeded(value)) {
      builder().create<YieldOp>(location, *value);
    }
  }

  for (size_t i = 0; i < ranges.size(); ++i) {
    popIterator();
  }

  if (mlir::failed(value)) {
    op->erase();
    return mlir::failure();
  }

  op->getResult(0).setType(getResultType(ranges, value->getType()));
  return op->getResult(0);
}

mlir::FailureOr<mlir::Value>
BuiltinCallLowerer::lowerArrayFor(const Call &call) {
  mlir::Location location = loc(call);

  return lowerIteratorExpression(
      call,
      [&](llvm::ArrayRef<mlir::Value> ranges) {
        return builder()
            .create<ArrayForOp>(location, builder().getNoneType(), ranges)
            .getOperation();
      },
      [&](llvm::ArrayRef<mlir::Value> ranges, mlir::Type yieldedType) {
        llvm::SmallVector<int64_t> shape;

        for (mlir::Value range : llvm::reverse(ranges)) {
          shape.push_back(mlir::cast<mlir::RankedTensorType>(range.getType())
                              .getDimSize(0));
        }

        llvm::append_range(shape, getShape(yieldedType));
        return mlir::RankedTensorType::get(
            shape, mlir::getElementTypeOrSelf(yieldedType));
      });
}

mlir::FailureOr<mlir::Value>
BuiltinCallLowerer::lowerReduction(const Call &call, ReductionKind kind) {
  mlir::Location location = loc(call);

  return lowerIteratorExpression(
      call,
      [&](llvm::ArrayRef<mlir::Value> ranges) {
        return builder()
            .create<ReductionOp>(location, builder().getNoneType(), kind,
                                 ranges)
            .getOperation();
      },
      [](llvm::ArrayRef<mlir::Value>, mlir::Type yieldedType) {
        return yieldedType;
      });
}

llvm::ArrayRef<llvm::StringRef> BuiltinCallLowerer::getBuiltinFunctionNames() {
  static const llvm::StringRef names[] = {
      "abs",       "acos",         "actualStream",
      "array",     "asin",         "assert",
      "atan",      "atan2",        "cardinality",
      "cat",       "ceil",         "change",
      "cos",       "cosh",         "cross",
      "delay",     "der",          "diagonal",
      "div",       "edge",         "exp",
      "fill",      "floor",        "getInstanceName",
      "homotopy",  "identity",     "inStream",
      "initial",   "integer",      "linspace",
      "log",       "log10",        "matrix",
      "max",       "min",          "mod",
      "ndims",     "noEvent",      "nthRoot",
      "ones",      "outerProduct", "pre",
      "product",   "pure",         "reinit",
      "rem",       "rooted",       "sample",
      "scalar",    "semiLinear",   "sign",
      "sin",       "sinh",         "size",
      "skew",      "smooth",       "spatialDistribution",
      "sqrt",      "sum",          "symmetric",
      "tan",       "tanh",         "terminal",
      "terminate", "transpose",    "vector",
      "zeros"};

  return names;
}

std::optional<mlir::FailureOr<llvm::SmallVector<mlir::Value>>>
BuiltinCallLowerer::lowerBuiltinCall(const Call &call) {
  Name calleeName = call.getCallee()->getName();
  std::string name;

  if (calleeName.global) {
    // Global names may refer to the built-in functions, as in '.sqrt(x)'.
    if (calleeName.parts.size() != 1 ||
        getClassTree().getRoot()->getChild(calleeName.parts[0])) {
      return std::nullopt;
    }

    name = calleeName.parts[0];
  } else if (calleeName.parts.size() == 1) {
    name = calleeName.parts[0];

    // The operators with function syntax can't be shadowed, while the other
    // functions can be redefined by the user.
    if (name != "der" && name != "initial" && name != "pure") {
      if (auto element = getClassTree().lookup(getScope(), name)) {
        if (!element->isClass() ||
            (element->classNode->getPredefined() != PredefinedClass::Integer &&
             element->classNode->getPredefined() != PredefinedClass::String)) {
          return std::nullopt;
        }
      }
    }
  } else if (calleeName.parts.size() == 2) {
    auto element = getClassTree().lookup(getScope(), calleeName.parts[0]);

    if (!element || !element->isClass() ||
        element->classNode->getPredefined() != PredefinedClass::Connections) {
      return std::nullopt;
    }

    name = "Connections." + calleeName.parts[1];
  } else {
    return std::nullopt;
  }

  mlir::Location location = loc(call);
  using Result = mlir::FailureOr<llvm::SmallVector<mlir::Value>>;

  auto single = [](mlir::FailureOr<mlir::Value> value) -> Result {
    if (mlir::failed(value)) {
      return mlir::failure();
    }

    return llvm::SmallVector<mlir::Value>{*value};
  };

  // Lower the arguments of the call, given the names of the parameters.
  auto lowerArguments = [&](llvm::ArrayRef<llvm::StringRef> parameters,
                            size_t minArguments)
      -> mlir::FailureOr<llvm::SmallVector<mlir::Value>> {
    auto arguments = getBuiltinArguments(call, parameters, minArguments);

    if (mlir::failed(arguments)) {
      return mlir::failure();
    }

    llvm::SmallVector<mlir::Value> values;

    for (const Expression *argument : *arguments) {
      if (!argument) {
        values.push_back(nullptr);
        continue;
      }

      auto value = lowerExpression(*argument);

      if (mlir::failed(value)) {
        return mlir::failure();
      }

      values.push_back(*value);
    }

    return values;
  };

  // Lower the arguments of variadic functions.
  auto lowerVariadicArguments =
      [&]() -> mlir::FailureOr<llvm::SmallVector<mlir::Value>> {
    if (!call.getNamedArguments().empty()) {
      return emitError(location, "named arguments are not allowed");
    }

    llvm::SmallVector<mlir::Value> values;

    for (const Child<Expression> &argument : call.getArguments()) {
      auto value = lowerExpression(*argument);

      if (mlir::failed(value)) {
        return mlir::failure();
      }

      values.push_back(*value);
    }

    return values;
  };

  // Create an operation whose result type is inferred, with the given
  // parameters.
  // Dimension numbers are one-based in the language and zero-based in the
  // dialect.
  auto toZeroBasedDimension = [&](mlir::Value &dimension) {
    auto result = toZeroBasedIndex(dimension, location);

    if (mlir::failed(result)) {
      return mlir::failure();
    }

    dimension = *result;
    return mlir::success();
  };

  auto inferred = [&](auto tag, llvm::ArrayRef<llvm::StringRef> parameters,
                      size_t minArguments,
                      std::optional<size_t> dimensionOperand =
                          std::nullopt) -> Result {
    using Op = typename decltype(tag)::type;

    if (!call.getIterators().empty()) {
      return emitError(location,
                       "iterators are not allowed for '" + name + "'");
    }

    auto operands = lowerArguments(parameters, minArguments);

    if (mlir::failed(operands)) {
      return mlir::failure();
    }

    if (llvm::is_contained(*operands, nullptr)) {
      return emitError(location, "missing arguments");
    }

    if (dimensionOperand && *dimensionOperand < operands->size() &&
        mlir::failed(toZeroBasedDimension((*operands)[*dimensionOperand]))) {
      return mlir::failure();
    }

    return single(createInferred<Op>(location, *operands));
  };

  auto variadic = [&](auto tag, std::optional<size_t> dimensionOperand =
                                    std::nullopt) -> Result {
    using Op = typename decltype(tag)::type;
    auto operands = lowerVariadicArguments();

    if (mlir::failed(operands)) {
      return mlir::failure();
    }

    if (dimensionOperand && *dimensionOperand < operands->size() &&
        mlir::failed(toZeroBasedDimension((*operands)[*dimensionOperand]))) {
      return mlir::failure();
    }

    return single(createInferred<Op>(location, *operands));
  };

  // Reductions, which can be applied to an array or used with iterators.
  auto reduction = [&](ReductionKind kind, auto binaryTag) -> Result {
    using BinaryOp = typename decltype(binaryTag)::type;

    if (!call.getIterators().empty()) {
      return single(lowerReduction(call, kind));
    }

    auto operands = lowerVariadicArguments();

    if (mlir::failed(operands)) {
      return mlir::failure();
    }

    if (operands->size() == 1) {
      return single(createInferred<ArrayReduceOp>(
          location, *operands,
          {builder().getNamedAttr(
              "kind", ReductionKindAttr::get(builder().getContext(), kind))}));
    }

    if constexpr (!std::is_same_v<BinaryOp, void>) {
      if (operands->size() == 2) {
        return single(createInferred<BinaryOp>(location, *operands));
      }
    }

    return emitError(location, "wrong number of arguments for '" + name + "'");
  };

  auto unary = [&](auto tag) { return inferred(tag, {"x"}, 1); };

  using llvm::StringRef;
  StringRef callee = name;

#define UNARY(NAME, OP)                                                        \
  if (callee == NAME)                                                          \
  return unary(TypeTag<OP>())

  // Numeric functions and conversions.
  UNARY("abs", AbsOp);
  UNARY("sign", SignOp);
  UNARY("sqrt", SqrtOp);

  if (callee == "nthRoot") {
    return inferred(TypeTag<NthRootOp>(), {"x", "n"}, 2);
  }

  if (callee == "Integer") {
    return unary(TypeTag<EnumToIntegerOp>());
  }

  if (callee == "String") {
    auto arguments = getBuiltinArguments(
        call,
        {"x", "minimumLength", "leftJustified", "significantDigits", "format"},
        1);

    if (mlir::failed(arguments)) {
      return Result(mlir::failure());
    }

    if (call.getArguments().size() > 1) {
      return emitError(location, "the options of 'String' must be given as "
                                 "named arguments");
    }

    llvm::SmallVector<mlir::Value, 5> values(5, nullptr);

    for (auto [index, argument] : llvm::enumerate(*arguments)) {
      if (argument) {
        auto value = lowerExpression(*argument);

        if (mlir::failed(value)) {
          return Result(mlir::failure());
        }

        values[index] = *value;
      }
    }

    return single(builder()
                      .create<ToStringOp>(
                          location, StringType::get(builder().getContext()),
                          values[0], values[1], values[2], values[3], values[4])
                      .getResult());
  }

  // Event-triggering mathematical functions.
  if (callee == "div") {
    return inferred(TypeTag<DivTruncOp>(), {"x", "y"}, 2);
  }

  if (callee == "mod") {
    return inferred(TypeTag<ModOp>(), {"x", "y"}, 2);
  }

  if (callee == "rem") {
    return inferred(TypeTag<RemOp>(), {"x", "y"}, 2);
  }

  UNARY("ceil", CeilOp);
  UNARY("floor", FloorOp);
  UNARY("integer", IntegerOp);

  if (callee == "delay") {
    return inferred(TypeTag<DelayOp>(), {"expr", "delayTime", "delayMax"}, 2);
  }

  if (callee == "spatialDistribution") {
    auto operands = lowerArguments({"in0", "in1", "x", "positiveVelocity",
                                    "initialPoints", "initialValues"},
                                   4);

    if (mlir::failed(operands)) {
      return Result(mlir::failure());
    }

    mlir::Type realType = RealType::get(builder().getContext());
    (*operands).resize(6, nullptr);

    auto op = builder().create<SpatialDistributionOp>(
        location, realType, realType, (*operands)[0], (*operands)[1],
        (*operands)[2], (*operands)[3], (*operands)[4], (*operands)[5]);

    return llvm::SmallVector<mlir::Value>{op.getOut0(), op.getOut1()};
  }

  // Elementary mathematical functions.
  UNARY("sin", SinOp);
  UNARY("cos", CosOp);
  UNARY("tan", TanOp);
  UNARY("asin", AsinOp);
  UNARY("acos", AcosOp);
  UNARY("atan", AtanOp);
  UNARY("sinh", SinhOp);
  UNARY("cosh", CoshOp);
  UNARY("tanh", TanhOp);
  UNARY("exp", ExpOp);
  UNARY("log", LogOp);
  UNARY("log10", Log10Op);

  if (callee == "atan2") {
    return inferred(TypeTag<Atan2Op>(), {"u1", "u2"}, 2);
  }

  // Derivative and special purpose operators.
  UNARY("der", DerOp);
  UNARY("cardinality", CardinalityOp);
  UNARY("inStream", InStreamOp);
  UNARY("actualStream", ActualStreamOp);

  if (callee == "homotopy") {
    return inferred(TypeTag<HomotopyOp>(), {"actual", "simplified"}, 2);
  }

  if (callee == "semiLinear") {
    return inferred(TypeTag<SemiLinearOp>(), {"x", "k_pos", "k_neg"}, 3);
  }

  if (callee == "getInstanceName") {
    return inferred(TypeTag<GetInstanceNameOp>(), {}, 0);
  }

  // Event-related operators.
  if (callee == "initial") {
    return inferred(TypeTag<InitialOp>(), {}, 0);
  }

  if (callee == "terminal") {
    return inferred(TypeTag<TerminalOp>(), {}, 0);
  }

  UNARY("noEvent", NoEventOp);

  if (callee == "smooth") {
    return inferred(TypeTag<SmoothOp>(), {"p", "expr"}, 2);
  }

  if (callee == "sample") {
    return inferred(TypeTag<SampleOp>(), {"start", "interval"}, 2);
  }

  UNARY("pre", PreOp);
  UNARY("edge", EdgeOp);
  UNARY("change", ChangeOp);

  // The purity marker doesn't affect the value of the expression.
  if (callee == "pure") {
    if (call.getArguments().size() != 1 || !call.getNamedArguments().empty()) {
      return emitError(location, "'pure' requires exactly one argument");
    }

    return lower(*call.getArguments()[0]);
  }

  // Array dimension and conversion functions.
  UNARY("ndims", NDimsOp);

  if (callee == "size") {
    return inferred(TypeTag<SizeOp>(), {"A", "i"}, 1, 1);
  }

  UNARY("scalar", ScalarOp);
  UNARY("vector", VectorOp);
  UNARY("matrix", MatrixOp);

  // Array constructor functions.
  UNARY("identity", IdentityOp);
  UNARY("diagonal", DiagonalOp);

  if (callee == "zeros") {
    return variadic(TypeTag<ZerosOp>());
  }

  if (callee == "ones") {
    return variadic(TypeTag<OnesOp>());
  }

  if (callee == "fill") {
    return variadic(TypeTag<FillOp>());
  }

  if (callee == "linspace") {
    return inferred(TypeTag<LinspaceOp>(), {"x1", "x2", "n"}, 3);
  }

  if (callee == "cat") {
    return variadic(TypeTag<CatOp>(), 0);
  }

  if (callee == "array") {
    if (!call.getIterators().empty()) {
      return single(lowerArrayFor(call));
    }

    return variadic(TypeTag<ArrayOp>());
  }

  // Reductions.
  if (callee == "min") {
    return reduction(ReductionKind::min, TypeTag<MinOp>());
  }

  if (callee == "max") {
    return reduction(ReductionKind::max, TypeTag<MaxOp>());
  }

  if (callee == "sum") {
    return reduction(ReductionKind::sum, TypeTag<void>());
  }

  if (callee == "product") {
    return reduction(ReductionKind::product, TypeTag<void>());
  }

  // Matrix and vector algebra functions.
  UNARY("transpose", TransposeOp);
  UNARY("symmetric", SymmetricOp);
  UNARY("skew", SkewOp);

  if (callee == "outerProduct") {
    return inferred(TypeTag<OuterProductOp>(), {"x", "y"}, 2);
  }

  if (callee == "cross") {
    return inferred(TypeTag<CrossOp>(), {"x", "y"}, 2);
  }

  // Operators of overconstrained connection graphs.
  if (callee == "Connections.isRoot") {
    return inferred(TypeTag<ConnectionsIsRootOp>(), {"a"}, 1);
  }

  if (callee == "Connections.rooted" || callee == "rooted") {
    return inferred(TypeTag<ConnectionsRootedOp>(), {"a"}, 1);
  }

  if (callee == "Connections.uniqueRootIndices") {
    return inferred(TypeTag<ConnectionsUniqueRootIndicesOp>(),
                    {"roots", "nodes", "message"}, 3);
  }

#undef UNARY

  // Operators usable only as equations or statements.
  if (callee == "assert" || callee == "terminate" || callee == "reinit" ||
      callee.starts_with("Connections.")) {
    return Result(emitError(location, "'" + name +
                                          "' can be used only as equation or "
                                          "statement"));
  }

  return std::nullopt;
}
} // namespace marco::import::modelica
