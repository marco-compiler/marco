#include "marco/Codegen/Lowering/BaseModelica/CallLowerer.h"
#include "llvm/ADT/StringSwitch.h"

using namespace ::marco;
using namespace ::marco::codegen;
using namespace ::mlir::bmodelica;

namespace marco::codegen::lowering::bmodelica {
CallLowerer::CallLowerer(BridgeInterface *bridge) : Lowerer(bridge) {}

std::optional<Results> CallLowerer::lower(const ast::bmodelica::Call &call) {
  const ast::bmodelica::ComponentReference *callee =
      call.getCallee()->cast<ast::bmodelica::ComponentReference>();

  std::optional<mlir::Operation *> calleeOp = resolveCallee(*callee);

  if (!calleeOp) {
    mlir::emitError(loc(callee->getLocation()))
        << "the name of a function can't have subscripts";

    return std::nullopt;
  }

  if (*calleeOp) {
    if (mlir::isa<FunctionOp, DerFunctionOp>(*calleeOp)) {
      // User-defined function.
      llvm::SmallVector<VariableOp> inputVariables;

      if (auto functionOp = mlir::dyn_cast<FunctionOp>(*calleeOp)) {
        getCustomFunctionInputVariables(inputVariables, functionOp);
      }

      if (auto derFunctionOp = mlir::dyn_cast<DerFunctionOp>(*calleeOp)) {
        if (!getDerivedFunction(derFunctionOp)) {
          mlir::emitError(loc(callee->getLocation()))
              << "can't find the function derived by '" << callee->getName()
              << "'";

          return std::nullopt;
        }

        getCustomFunctionInputVariables(inputVariables, derFunctionOp);
      }

      llvm::SmallVector<std::string, 3> argNames;
      llvm::SmallVector<mlir::Value, 3> argValues;

      if (!lowerCustomFunctionArgs(call, inputVariables, argNames, argValues)) {
        return std::nullopt;
      }
      assert(argNames.empty() && "Named arguments not supported yet");

      llvm::SmallVector<int64_t, 3> expectedArgRanks;
      getFunctionExpectedArgRanks(*calleeOp, expectedArgRanks);

      llvm::SmallVector<mlir::Type, 1> scalarizedResultTypes;
      getFunctionResultTypes(*calleeOp, scalarizedResultTypes);

      llvm::SmallVector<mlir::Type, 1> resultTypes;

      if (argValues.size() != expectedArgRanks.size()) {
        emitErrorNumArguments(callee->getElement(0)->getName(),
                              callee->getElement(0)->getLocation(),
                              argValues.size(), expectedArgRanks.size());
        return std::nullopt;
      }

      if (!getVectorizedResultTypes(argValues, expectedArgRanks,
                                    scalarizedResultTypes, resultTypes)) {
        emitVectorizationError(call);
        return std::nullopt;
      }

      auto callOp = builder().create<CallOp>(loc(call.getLocation()),
                                             getSymbolRefFromRoot(*calleeOp),
                                             resultTypes, argValues);

      std::vector<Reference> results;

      for (auto result : callOp->getResults()) {
        results.push_back(Reference::ssa(builder(), result));
      }

      return Results(results.begin(), results.end());
    }

    // Check if it's an implicit record constructor.
    if (auto recordConstructor = mlir::dyn_cast<RecordOp>(*calleeOp)) {
      llvm::SmallVector<VariableOp> inputVariables;
      getRecordConstructorInputVariables(inputVariables, recordConstructor);

      llvm::SmallVector<std::string, 3> argNames;
      llvm::SmallVector<mlir::Value, 3> argValues;
      if (!lowerRecordConstructorArgs(call, inputVariables, argNames,
                                      argValues)) {
        return std::nullopt;
      }
      assert(argNames.empty() && "Named args for records not yet supported");

      mlir::SymbolRefAttr symbol = getSymbolRefFromRoot(recordConstructor);

      mlir::Value result = builder().create<RecordCreateOp>(
          loc(call.getLocation()),
          RecordType::get(builder().getContext(), symbol), argValues);

      return Reference::ssa(builder(), result);
    }
  }

  if (isBuiltInFunction(*callee)) {
    // Built-in function.
    return dispatchBuiltInFunctionCall(call);
  }

  // The function doesn't exist.
  emitUndeclaredFunctionError(callee->getName(),
                              loc(callee->getElement(0)->getLocation()),
                              call.getNumOfArguments());

  return std::nullopt;
}

std::optional<mlir::Operation *>
CallLowerer::resolveCallee(const ast::bmodelica::ComponentReference &callee) {
  size_t pathLength = callee.getPathLength();
  assert(callee.getPathLength() > 0);

  for (size_t i = 0; i < pathLength; ++i) {
    if (callee.getElement(i)->getNumOfSubscripts() != 0) {
      return std::nullopt;
    }
  }

  mlir::Operation *result =
      resolveSymbolName(callee.getElement(0)->getName(), getLookupScope());

  for (size_t i = 1; i < pathLength; ++i) {
    if (result == nullptr) {
      return nullptr;
    }

    // Only classes have inner symbols.
    if (!result->hasTrait<mlir::OpTrait::SymbolTable>()) {
      return nullptr;
    }

    result = getSymbolTables().lookupSymbolIn(
        result, builder().getStringAttr(callee.getElement(i)->getName()));
  }

  return result;
}

std::optional<mlir::Value>
CallLowerer::lowerArg(const ast::bmodelica::Expression &expression) {
  return lowerSingleValue(expression);
}

bool CallLowerer::verifyOnlyPositionalArgs(const ast::bmodelica::Call &call) {
  std::string name =
      call.getCallee()->cast<ast::bmodelica::ComponentReference>()->getName();

  for (const auto &arg : call.getArguments()) {
    if (arg->isa<ast::bmodelica::NamedFunctionArgument>()) {
      mlir::emitError(loc(arg->getLocation()))
          << "named arguments are not supported yet (in the call to '" << name
          << "')";

      return false;
    }

    if (arg->isa<ast::bmodelica::ReductionFunctionArgument>()) {
      mlir::emitError(loc(arg->getLocation()))
          << "'" << name << "' doesn't support reductions";

      return false;
    }
  }

  return true;
}

bool CallLowerer::verifyArgIsArray(const ast::bmodelica::Call &call,
                                   mlir::Value arg,
                                   std::optional<int64_t> rank) {
  auto type = mlir::dyn_cast<mlir::ShapedType>(arg.getType());

  if (type && (!rank || type.getRank() == *rank)) {
    return true;
  }

  auto diagnostic = mlir::emitError(loc(call.getLocation()));

  diagnostic
      << "the argument of '"
      << call.getCallee()->cast<ast::bmodelica::ComponentReference>()->getName()
      << "' must be an array";

  if (rank) {
    diagnostic << " with " << *rank << " dimensions";
  }

  return false;
}

FunctionOp CallLowerer::getDerivedFunction(DerFunctionOp derFunctionOp) {
  auto moduleOp = derFunctionOp->getParentOfType<mlir::ModuleOp>();
  llvm::DenseSet<mlir::Operation *> visited;
  mlir::Operation *current = derFunctionOp;

  while (auto derOp = mlir::dyn_cast_if_present<DerFunctionOp>(current)) {
    // The derivatives may refer to each other.
    if (!visited.insert(current).second) {
      return nullptr;
    }

    current =
        resolveSymbol(moduleOp, getSymbolTables(), derOp.getDerivedFunction());
  }

  return mlir::dyn_cast_if_present<FunctionOp>(current);
}

void CallLowerer::emitVectorizationError(const ast::bmodelica::Call &call) {
  mlir::emitError(loc(call.getLocation()))
      << "can't vectorize the call to '"
      << call.getCallee()->cast<ast::bmodelica::ComponentReference>()->getName()
      << "', as its arguments have incompatible shapes";
}

void CallLowerer::getCustomFunctionInputVariables(
    llvm::SmallVectorImpl<mlir::bmodelica::VariableOp> &inputVariables,
    FunctionOp functionOp) {
  for (VariableOp variableOp : functionOp.getVariables()) {
    if (variableOp.isInput()) {
      inputVariables.push_back(variableOp);
    }
  }
}

void CallLowerer::getCustomFunctionInputVariables(
    llvm::SmallVectorImpl<mlir::bmodelica::VariableOp> &inputVariables,
    DerFunctionOp derFunctionOp) {
  auto moduleOp = derFunctionOp->getParentOfType<mlir::ModuleOp>();

  mlir::Operation *derivedFunctionOp = resolveSymbol(
      moduleOp, getSymbolTables(), derFunctionOp.getDerivedFunction());

  while (mlir::isa_and_nonnull<DerFunctionOp>(derivedFunctionOp)) {
    auto baseDerFunctionOp =
        mlir::cast_if_present<DerFunctionOp>(derivedFunctionOp);

    derivedFunctionOp = resolveSymbol(moduleOp, getSymbolTables(),
                                      baseDerFunctionOp.getDerivedFunction());
  }

  assert(derivedFunctionOp && "Derived function not found");
  auto functionOp = mlir::cast<FunctionOp>(derivedFunctionOp);
  getCustomFunctionInputVariables(inputVariables, functionOp);
}

bool CallLowerer::lowerCustomFunctionArgs(
    const ast::bmodelica::Call &call, llvm::ArrayRef<VariableOp> calleeInputs,
    llvm::SmallVectorImpl<std::string> &argNames,
    llvm::SmallVectorImpl<mlir::Value> &argValues) {
  if (!verifyOnlyPositionalArgs(call)) {
    return false;
  }

  size_t numOfArgs = call.getNumOfArguments();

  bool existsNamedArgument = false;

  for (size_t i = 0; i < numOfArgs && !existsNamedArgument; ++i) {
    if (call.getArgument(i)->isa<ast::bmodelica::NamedFunctionArgument>()) {
      existsNamedArgument = true;
    }
  }

  size_t argIndex = 0;

  // Process the unnamed arguments.
  while (argIndex < numOfArgs &&
         !call.getArgument(argIndex)
              ->isa<ast::bmodelica::NamedFunctionArgument>()) {
    auto arg = call.getArgument(argIndex)
                   ->cast<ast::bmodelica::ExpressionFunctionArgument>();

    auto argValue = lowerArg(*arg->getExpression());
    if (!argValue) {
      return false;
    }
    argValues.push_back(*argValue);

    if (existsNamedArgument) {
      VariableOp variableOp = calleeInputs[argIndex];
      argNames.push_back(variableOp.getSymName().str());
    }

    ++argIndex;
  }

  // Process the named arguments.
  while (argIndex < numOfArgs) {
    auto arg = call.getArgument(argIndex)
                   ->cast<ast::bmodelica::NamedFunctionArgument>();

    auto argValue =
        lowerArg(*arg->getValue()
                      ->cast<ast::bmodelica::ExpressionFunctionArgument>()
                      ->getExpression());
    if (!argValue) {
      return false;
    }
    argValues.push_back(*argValue);

    argNames.push_back(arg->getName().str());
    ++argIndex;
  }

  return true;
}

void CallLowerer::getRecordConstructorInputVariables(
    llvm::SmallVectorImpl<mlir::bmodelica::VariableOp> &inputVariables,
    mlir::bmodelica::RecordOp recordOp) {
  for (VariableOp variableOp : recordOp.getVariables()) {
    if (variableOp.isInput()) {
      inputVariables.push_back(variableOp);
    }
  }
}

bool CallLowerer::lowerRecordConstructorArgs(
    const ast::bmodelica::Call &call,
    llvm::ArrayRef<mlir::bmodelica::VariableOp> calleeInputs,
    llvm::SmallVectorImpl<std::string> &argNames,
    llvm::SmallVectorImpl<mlir::Value> &argValues) {
  if (!verifyOnlyPositionalArgs(call)) {
    return false;
  }

  size_t numOfArgs = call.getNumOfArguments();
  bool existsNamedArgument = false;

  for (size_t i = 0; i < numOfArgs && !existsNamedArgument; ++i) {
    if (call.getArgument(i)->isa<ast::bmodelica::NamedFunctionArgument>()) {
      existsNamedArgument = true;
    }
  }

  size_t argIndex = 0;

  // Process the unnamed arguments.
  while (argIndex < numOfArgs &&
         !call.getArgument(argIndex)
              ->isa<ast::bmodelica::NamedFunctionArgument>()) {
    auto arg = call.getArgument(argIndex)
                   ->cast<ast::bmodelica::ExpressionFunctionArgument>();

    auto argValue = lowerArg(*arg->getExpression());
    if (!argValue) {
      return false;
    }
    argValues.push_back(*argValue);

    if (existsNamedArgument) {
      VariableOp variableOp = calleeInputs[argIndex];
      argNames.push_back(variableOp.getSymName().str());
    }

    ++argIndex;
  }

  // Process the named arguments.
  while (argIndex < numOfArgs) {
    auto arg = call.getArgument(argIndex)
                   ->cast<ast::bmodelica::NamedFunctionArgument>();

    auto argValue =
        lowerArg(*arg->getValue()
                      ->cast<ast::bmodelica::ExpressionFunctionArgument>()
                      ->getExpression());
    if (!argValue) {
      return false;
    }
    argValues.push_back(*argValue);

    argNames.push_back(arg->getName().str());
    ++argIndex;
  }

  return true;
}

bool CallLowerer::lowerBuiltInFunctionArgs(
    const ast::bmodelica::Call &call,
    llvm::SmallVectorImpl<mlir::Value> &args) {
  if (!verifyOnlyPositionalArgs(call)) {
    return false;
  }

  for (size_t i = 0, e = call.getNumOfArguments(); i < e; ++i) {
    auto arg = lowerBuiltInFunctionArg(
        *call.getArgument(i)
             ->cast<ast::bmodelica::ExpressionFunctionArgument>());
    if (!arg) {
      return false;
    }
    args.push_back(*arg);
  }

  return true;
}

std::optional<mlir::Value> CallLowerer::lowerBuiltInFunctionArg(
    const ast::bmodelica::FunctionArgument &arg) {
  auto *expressionArg = arg.cast<ast::bmodelica::ExpressionFunctionArgument>();
  return lowerArg(*expressionArg->getExpression());
}

void CallLowerer::getFunctionExpectedArgRanks(
    mlir::Operation *op, llvm::SmallVectorImpl<int64_t> &ranks) {
  assert((mlir::isa<FunctionOp, DerFunctionOp>(op)));

  if (auto functionOp = mlir::dyn_cast<FunctionOp>(op)) {
    mlir::FunctionType functionType = functionOp.getFunctionType();

    for (mlir::Type type : functionType.getInputs()) {
      if (auto shapedType = mlir::dyn_cast<mlir::ShapedType>(type)) {
        ranks.push_back(shapedType.getRank());
      } else {
        ranks.push_back(0);
      }
    }

    return;
  }

  if (auto derFunctionOp = mlir::dyn_cast<DerFunctionOp>(op)) {
    auto moduleOp = derFunctionOp->getParentOfType<mlir::ModuleOp>();

    mlir::Operation *derivedFunctionOp = resolveSymbol(
        moduleOp, getSymbolTables(), derFunctionOp.getDerivedFunction());

    while (mlir::isa_and_nonnull<DerFunctionOp>(derivedFunctionOp)) {
      auto baseDerFunctionOp = mlir::cast<DerFunctionOp>(derivedFunctionOp);

      derivedFunctionOp = resolveSymbol(moduleOp, getSymbolTables(),
                                        baseDerFunctionOp.getDerivedFunction());
    }

    assert(derivedFunctionOp && "Derived function not found");
    auto functionOp = mlir::cast<FunctionOp>(derivedFunctionOp);

    mlir::FunctionType functionType = functionOp.getFunctionType();

    for (mlir::Type type : functionType.getInputs()) {
      if (auto shapedType = mlir::dyn_cast<mlir::ShapedType>(type)) {
        ranks.push_back(shapedType.getRank());
      } else {
        ranks.push_back(0);
      }
    }

    return;
  }
}

void CallLowerer::getFunctionResultTypes(
    mlir::Operation *op, llvm::SmallVectorImpl<mlir::Type> &types) {
  assert((mlir::isa<FunctionOp, DerFunctionOp>(op)));

  if (auto functionOp = mlir::dyn_cast<FunctionOp>(op)) {
    mlir::FunctionType functionType = functionOp.getFunctionType();
    auto resultTypes = functionType.getResults();
    types.append(resultTypes.begin(), resultTypes.end());
    return;
  }

  if (auto derFunctionOp = mlir::dyn_cast<DerFunctionOp>(op)) {
    auto moduleOp = derFunctionOp->getParentOfType<mlir::ModuleOp>();

    mlir::Operation *derivedFunctionOp = resolveSymbol(
        moduleOp, getSymbolTables(), derFunctionOp.getDerivedFunction());

    while (mlir::isa_and_nonnull<DerFunctionOp>(derivedFunctionOp)) {
      auto baseDerFunctionOp = mlir::cast<DerFunctionOp>(derivedFunctionOp);

      derivedFunctionOp = resolveSymbol(moduleOp, getSymbolTables(),
                                        baseDerFunctionOp.getDerivedFunction());
    }

    assert(derivedFunctionOp && "Derived function not found");
    auto functionOp = mlir::cast<FunctionOp>(derivedFunctionOp);

    mlir::FunctionType functionType = functionOp.getFunctionType();
    auto resultTypes = functionType.getResults();
    types.append(resultTypes.begin(), resultTypes.end());

    return;
  }
}

bool CallLowerer::getVectorizedResultTypes(
    llvm::ArrayRef<mlir::Value> args, llvm::ArrayRef<int64_t> expectedArgRanks,
    llvm::ArrayRef<mlir::Type> scalarizedResultTypes,
    llvm::SmallVectorImpl<mlir::Type> &inferredResultTypes) const {
  assert(args.size() == expectedArgRanks.size());

  llvm::SmallVector<int64_t, 3> dimensions;

  for (size_t argIndex = 0, e = args.size(); argIndex < e; ++argIndex) {
    mlir::Value arg = args[argIndex];
    mlir::Type argType = arg.getType();
    auto argShapedType = mlir::dyn_cast<mlir::ShapedType>(argType);

    int64_t argExpectedRank = expectedArgRanks[argIndex];
    int64_t argActualRank = 0;

    if (argShapedType) {
      argActualRank = argShapedType.getRank();
    }

    if (argIndex == 0) {
      // If this is the first argument, then it will determine the
      // rank and dimensions of the result array, although the dimensions
      // can be also specialized by the other arguments if initially unknown.

      for (int64_t i = 0; i < argActualRank - argExpectedRank; ++i) {
        dimensions.push_back(argShapedType.getDimSize(i));
      }
    } else {
      // The rank difference must match with the one given by the first
      // argument, independently of the dimensions sizes.

      if (argActualRank !=
          argExpectedRank + static_cast<int64_t>(dimensions.size())) {
        return false;
      }

      for (int64_t i = 0; i < argActualRank - argExpectedRank; ++i) {
        int64_t dimension = argShapedType.getDimSize(i);

        // If the dimension is dynamic, then no further checks or
        // specializations are possible.
        if (dimension == mlir::ShapedType::kDynamic) {
          continue;
        }

        // If the dimension determined by the first argument is fixed, then
        // also the dimension of the other arguments must match (when that's
        // fixed too).

        if (dimensions[i] != mlir::ShapedType::kDynamic &&
            dimensions[i] != dimension) {
          return false;
        }

        // If the dimension determined by the first argument is dynamic, then
        // set it to a required size.
        if (dimensions[i] == mlir::ShapedType::kDynamic) {
          dimensions[i] = dimension;
        }
      }
    }
  }

  for (mlir::Type scalarizedResultType : scalarizedResultTypes) {
    llvm::SmallVector<int64_t, 3> shape;
    shape.append(dimensions);

    if (auto shapedType =
            mlir::dyn_cast<mlir::ShapedType>(scalarizedResultType)) {
      auto previousShape = shapedType.getShape();
      shape.append(previousShape.begin(), previousShape.end());

      inferredResultTypes.push_back(
          mlir::RankedTensorType::get(shape, shapedType.getElementType()));
    } else {
      if (shape.empty()) {
        inferredResultTypes.push_back(scalarizedResultType);
      } else {
        inferredResultTypes.push_back(
            mlir::RankedTensorType::get(shape, scalarizedResultType));
      }
    }
  }

  return true;
}

bool CallLowerer::isBuiltInFunction(
    const ast::bmodelica::ComponentReference &functionName) const {
  if (functionName.getPathLength() != 1) {
    return false;
  }

  if (functionName.getElement(0)->getNumOfSubscripts() != 0) {
    return false;
  }

  return llvm::StringSwitch<bool>(functionName.getElement(0)->getName())
      .Case("abs", true)
      .Case("acos", true)
      .Case("asin", true)
      .Case("assert", true)
      .Case("atan", true)
      .Case("atan2", true)
      .Case("ceil", true)
      .Case("cos", true)
      .Case("cosh", true)
      .Case("der", true)
      .Case("diagonal", true)
      .Case("div", true)
      .Case("exp", true)
      .Case("fill", true)
      .Case("floor", true)
      .Case("identity", true)
      .Case("integer", true)
      .Case("linspace", true)
      .Case("log", true)
      .Case("log10", true)
      .Case("max", true)
      .Case("min", true)
      .Case("mod", true)
      .Case("ndims", true)
      .Case("ones", true)
      .Case("product", true)
      .Case("rem", true)
      .Case("sign", true)
      .Case("sin", true)
      .Case("sinh", true)
      .Case("size", true)
      .Case("sqrt", true)
      .Case("sum", true)
      .Case("symmetric", true)
      .Case("tan", true)
      .Case("tanh", true)
      .Case("transpose", true)
      .Case("zeros", true)
      .Default(false);
}

std::optional<Results>
CallLowerer::dispatchBuiltInFunctionCall(const ast::bmodelica::Call &call) {
  auto callee = call.getCallee()
                    ->cast<ast::bmodelica::ComponentReference>()
                    ->getElement(0)
                    ->getName();

  if (callee == "abs") {
    return abs(call);
  }

  if (callee == "acos") {
    return acos(call);
  }

  if (callee == "asin") {
    return asin(call);
  }

  if (callee == "assert") {
    return builtinAssert(call);
  }

  if (callee == "atan") {
    return atan(call);
  }

  if (callee == "atan2") {
    return atan2(call);
  }

  if (callee == "ceil") {
    return ceil(call);
  }

  if (callee == "cos") {
    return cos(call);
  }

  if (callee == "cosh") {
    return cosh(call);
  }

  if (callee == "der") {
    return der(call);
  }

  if (callee == "diagonal") {
    return diagonal(call);
  }

  if (callee == "div") {
    return div(call);
  }

  if (callee == "exp") {
    return exp(call);
  }

  if (callee == "fill") {
    return fill(call);
  }

  if (callee == "floor") {
    return floor(call);
  }

  if (callee == "identity") {
    return identity(call);
  }

  if (callee == "integer") {
    return integer(call);
  }

  if (callee == "linspace") {
    return linspace(call);
  }

  if (callee == "log") {
    return log(call);
  }

  if (callee == "log10") {
    return log10(call);
  }

  if (callee == "max") {
    return max(call);
  }

  if (callee == "min") {
    return min(call);
  }

  if (callee == "mod") {
    return mod(call);
  }

  if (callee == "ndims") {
    return ndims(call);
  }

  if (callee == "ones") {
    return ones(call);
  }

  if (callee == "product") {
    return product(call);
  }

  if (callee == "rem") {
    return rem(call);
  }

  if (callee == "sign") {
    return sign(call);
  }

  if (callee == "sin") {
    return sin(call);
  }

  if (callee == "sinh") {
    return sinh(call);
  }

  if (callee == "size") {
    return size(call);
  }

  if (callee == "sqrt") {
    return sqrt(call);
  }

  if (callee == "sum") {
    return sum(call);
  }

  if (callee == "symmetric") {
    return symmetric(call);
  }

  if (callee == "tan") {
    return tan(call);
  }

  if (callee == "tanh") {
    return tanh(call);
  }

  if (callee == "transpose") {
    return transpose(call);
  }

  if (callee == "zeros") {
    return zeros(call);
  }

  llvm_unreachable("Unknown built-in function");
  return {};
}

void CallLowerer::emitErrorNumArguments(llvm::StringRef function,
                                        const marco::SourceRange &location,
                                        unsigned int actualNum,
                                        unsigned int expectedNum) {
  std::string errorString =
      function.str() + ": expected " + std::to_string(expectedNum) +
      " argument(s) but got " + std::to_string(actualNum) + ".";
  mlir::emitError(loc(location)) << errorString;
}
void CallLowerer::emitErrorNumArgumentsRange(llvm::StringRef function,
                                             const marco::SourceRange &location,
                                             unsigned int actualNum,
                                             unsigned int minExpectedNum,
                                             unsigned int maxExpectedNum) {
  std::string errorString =
      function.str() + ": expected " +
      ((maxExpectedNum == 0) ? "at least " + std::to_string(minExpectedNum)
                             : "between " + std::to_string(minExpectedNum) +
                                   " and " + std::to_string(maxExpectedNum)) +
      " argument(s) but got " + std::to_string(actualNum) + ".";
  mlir::emitError(loc(location)) << errorString;
}

std::optional<Results> CallLowerer::abs(const ast::bmodelica::Call &call) {
  assert(
      call.getCallee()->cast<ast::bmodelica::ComponentReference>()->getName() ==
      "abs");

  constexpr unsigned int expectedNumArgs = 1;
  if (call.getNumOfArguments() != expectedNumArgs) {
    emitErrorNumArguments("abs", call.getLocation(), call.getNumOfArguments(),
                          expectedNumArgs);
    return std::nullopt;
  }

  llvm::SmallVector<mlir::Value, 1> args;
  if (!lowerBuiltInFunctionArgs(call, args)) {
    return std::nullopt;
  }

  llvm::SmallVector<int64_t, 1> expectedArgRanks;
  expectedArgRanks.push_back(0);

  llvm::SmallVector<mlir::Type, 1> scalarizedResultTypes;
  scalarizedResultTypes.push_back(args[0].getType());

  llvm::SmallVector<mlir::Type, 1> resultTypes;

  if (!getVectorizedResultTypes(args, expectedArgRanks, scalarizedResultTypes,
                                resultTypes)) {
    emitVectorizationError(call);
    return std::nullopt;
  }

  assert(resultTypes.size() == 1);

  mlir::Value result =
      builder().create<AbsOp>(loc(call.getLocation()), resultTypes[0], args[0]);

  return Reference::ssa(builder(), result);
}

std::optional<Results> CallLowerer::acos(const ast::bmodelica::Call &call) {
  assert(
      call.getCallee()->cast<ast::bmodelica::ComponentReference>()->getName() ==
      "acos");

  constexpr unsigned int expectedNumArgs = 1;
  if (call.getNumOfArguments() != expectedNumArgs) {
    emitErrorNumArguments("acos", call.getLocation(), call.getNumOfArguments(),
                          expectedNumArgs);
    return std::nullopt;
  }

  llvm::SmallVector<mlir::Value, 1> args;
  if (!lowerBuiltInFunctionArgs(call, args)) {
    return std::nullopt;
  }

  llvm::SmallVector<int64_t, 1> expectedArgRanks;
  expectedArgRanks.push_back(0);

  llvm::SmallVector<mlir::Type, 1> scalarizedResultTypes;
  scalarizedResultTypes.push_back(RealType::get(builder().getContext()));

  llvm::SmallVector<mlir::Type, 1> resultTypes;

  if (!getVectorizedResultTypes(args, expectedArgRanks, scalarizedResultTypes,
                                resultTypes)) {
    emitVectorizationError(call);
    return std::nullopt;
  }

  assert(resultTypes.size() == 1);

  mlir::Value result = builder().create<AcosOp>(loc(call.getLocation()),
                                                resultTypes[0], args[0]);

  return Reference::ssa(builder(), result);
}

std::optional<Results> CallLowerer::asin(const ast::bmodelica::Call &call) {
  assert(
      call.getCallee()->cast<ast::bmodelica::ComponentReference>()->getName() ==
      "asin");

  constexpr unsigned int expectedNumArgs = 1;
  if (call.getNumOfArguments() != expectedNumArgs) {
    emitErrorNumArguments("asin", call.getLocation(), call.getNumOfArguments(),
                          expectedNumArgs);
    return std::nullopt;
  }

  llvm::SmallVector<mlir::Value, 1> args;
  if (!lowerBuiltInFunctionArgs(call, args)) {
    return std::nullopt;
  }

  llvm::SmallVector<int64_t, 1> expectedArgRanks;
  expectedArgRanks.push_back(0);

  llvm::SmallVector<mlir::Type, 1> scalarizedResultTypes;
  scalarizedResultTypes.push_back(RealType::get(builder().getContext()));

  llvm::SmallVector<mlir::Type, 1> resultTypes;

  if (!getVectorizedResultTypes(args, expectedArgRanks, scalarizedResultTypes,
                                resultTypes)) {
    emitVectorizationError(call);
    return std::nullopt;
  }

  assert(resultTypes.size() == 1);

  mlir::Value result = builder().create<AsinOp>(loc(call.getLocation()),
                                                resultTypes[0], args[0]);

  return Reference::ssa(builder(), result);
}

std::optional<Results> CallLowerer::atan(const ast::bmodelica::Call &call) {
  assert(
      call.getCallee()->cast<ast::bmodelica::ComponentReference>()->getName() ==
      "atan");

  constexpr unsigned int expectedNumArgs = 1;
  if (call.getNumOfArguments() != expectedNumArgs) {
    emitErrorNumArguments("atan", call.getLocation(), call.getNumOfArguments(),
                          expectedNumArgs);
    return std::nullopt;
  }

  llvm::SmallVector<mlir::Value, 1> args;
  if (!lowerBuiltInFunctionArgs(call, args)) {
    return std::nullopt;
  }

  llvm::SmallVector<int64_t, 1> expectedArgRanks;
  expectedArgRanks.push_back(0);

  llvm::SmallVector<mlir::Type, 1> scalarizedResultTypes;
  scalarizedResultTypes.push_back(RealType::get(builder().getContext()));

  llvm::SmallVector<mlir::Type, 1> resultTypes;

  if (!getVectorizedResultTypes(args, expectedArgRanks, scalarizedResultTypes,
                                resultTypes)) {
    emitVectorizationError(call);
    return std::nullopt;
  }

  assert(resultTypes.size() == 1);

  mlir::Value result = builder().create<AtanOp>(loc(call.getLocation()),
                                                resultTypes[0], args[0]);

  return Reference::ssa(builder(), result);
}

std::optional<Results> CallLowerer::atan2(const ast::bmodelica::Call &call) {
  assert(
      call.getCallee()->cast<ast::bmodelica::ComponentReference>()->getName() ==
      "atan2");

  constexpr unsigned int expectedNumArgs = 2;
  if (call.getNumOfArguments() != expectedNumArgs) {
    emitErrorNumArguments("atan2", call.getLocation(), call.getNumOfArguments(),
                          expectedNumArgs);
    return std::nullopt;
  }
  llvm::SmallVector<mlir::Value, 2> args;
  if (!lowerBuiltInFunctionArgs(call, args)) {
    return std::nullopt;
  }

  llvm::SmallVector<int64_t, 2> expectedArgRanks;
  expectedArgRanks.push_back(0);
  expectedArgRanks.push_back(0);

  llvm::SmallVector<mlir::Type, 1> scalarizedResultTypes;
  scalarizedResultTypes.push_back(RealType::get(builder().getContext()));

  llvm::SmallVector<mlir::Type, 1> resultTypes;

  if (!getVectorizedResultTypes(args, expectedArgRanks, scalarizedResultTypes,
                                resultTypes)) {
    emitVectorizationError(call);
    return std::nullopt;
  }

  assert(resultTypes.size() == 1);

  mlir::Value result = builder().create<Atan2Op>(
      loc(call.getLocation()), resultTypes[0], args[0], args[1]);

  return Reference::ssa(builder(), result);
}

std::optional<Results> CallLowerer::ceil(const ast::bmodelica::Call &call) {
  assert(
      call.getCallee()->cast<ast::bmodelica::ComponentReference>()->getName() ==
      "ceil");

  constexpr unsigned int expectedNumArgs = 1;
  if (call.getNumOfArguments() != expectedNumArgs) {
    emitErrorNumArguments("ceil", call.getLocation(), call.getNumOfArguments(),
                          expectedNumArgs);
    return std::nullopt;
  }

  llvm::SmallVector<mlir::Value, 1> args;
  if (!lowerBuiltInFunctionArgs(call, args)) {
    return std::nullopt;
  }

  llvm::SmallVector<int64_t, 1> expectedArgRanks;
  expectedArgRanks.push_back(0);

  llvm::SmallVector<mlir::Type, 1> scalarizedResultTypes;
  scalarizedResultTypes.push_back(RealType::get(builder().getContext()));

  llvm::SmallVector<mlir::Type, 1> resultTypes;

  if (!getVectorizedResultTypes(args, expectedArgRanks, scalarizedResultTypes,
                                resultTypes)) {
    emitVectorizationError(call);
    return std::nullopt;
  }

  assert(resultTypes.size() == 1);

  mlir::Value result = builder().create<CeilOp>(loc(call.getLocation()),
                                                resultTypes[0], args[0]);

  return Reference::ssa(builder(), result);
}

std::optional<Results> CallLowerer::cos(const ast::bmodelica::Call &call) {
  assert(
      call.getCallee()->cast<ast::bmodelica::ComponentReference>()->getName() ==
      "cos");

  constexpr unsigned int expectedNumArgs = 1;
  if (call.getNumOfArguments() != expectedNumArgs) {
    emitErrorNumArguments("cos", call.getLocation(), call.getNumOfArguments(),
                          expectedNumArgs);
    return std::nullopt;
  }

  llvm::SmallVector<mlir::Value, 1> args;
  if (!lowerBuiltInFunctionArgs(call, args)) {
    return std::nullopt;
  }

  llvm::SmallVector<int64_t, 1> expectedArgRanks;
  expectedArgRanks.push_back(0);

  llvm::SmallVector<mlir::Type, 1> scalarizedResultTypes;
  scalarizedResultTypes.push_back(RealType::get(builder().getContext()));

  llvm::SmallVector<mlir::Type, 1> resultTypes;

  if (!getVectorizedResultTypes(args, expectedArgRanks, scalarizedResultTypes,
                                resultTypes)) {
    emitVectorizationError(call);
    return std::nullopt;
  }

  assert(resultTypes.size() == 1);

  mlir::Value result =
      builder().create<CosOp>(loc(call.getLocation()), resultTypes[0], args[0]);

  return Reference::ssa(builder(), result);
}

std::optional<Results> CallLowerer::cosh(const ast::bmodelica::Call &call) {
  assert(
      call.getCallee()->cast<ast::bmodelica::ComponentReference>()->getName() ==
      "cosh");

  constexpr unsigned int expectedNumArgs = 1;
  if (call.getNumOfArguments() != expectedNumArgs) {
    emitErrorNumArguments("cosh", call.getLocation(), call.getNumOfArguments(),
                          expectedNumArgs);
    return std::nullopt;
  }

  llvm::SmallVector<mlir::Value, 1> args;
  if (!lowerBuiltInFunctionArgs(call, args)) {
    return std::nullopt;
  }

  llvm::SmallVector<int64_t, 1> expectedArgRanks;
  expectedArgRanks.push_back(0);

  llvm::SmallVector<mlir::Type, 1> scalarizedResultTypes;
  scalarizedResultTypes.push_back(RealType::get(builder().getContext()));

  llvm::SmallVector<mlir::Type, 1> resultTypes;

  if (!getVectorizedResultTypes(args, expectedArgRanks, scalarizedResultTypes,
                                resultTypes)) {
    emitVectorizationError(call);
    return std::nullopt;
  }

  assert(resultTypes.size() == 1);

  mlir::Value result = builder().create<CoshOp>(loc(call.getLocation()),
                                                resultTypes[0], args[0]);

  return Reference::ssa(builder(), result);
}

std::optional<Results> CallLowerer::der(const ast::bmodelica::Call &call) {
  assert(
      call.getCallee()->cast<ast::bmodelica::ComponentReference>()->getName() ==
      "der");

  constexpr unsigned int expectedNumArgs = 1;
  if (call.getNumOfArguments() != expectedNumArgs) {
    emitErrorNumArguments("der", call.getLocation(), call.getNumOfArguments(),
                          expectedNumArgs);
    return std::nullopt;
  }

  llvm::SmallVector<mlir::Value, 1> args;
  if (!lowerBuiltInFunctionArgs(call, args)) {
    return std::nullopt;
  }

  llvm::SmallVector<int64_t, 1> expectedArgRanks;
  expectedArgRanks.push_back(0);

  llvm::SmallVector<mlir::Type, 1> scalarizedResultTypes;
  scalarizedResultTypes.push_back(RealType::get(builder().getContext()));

  llvm::SmallVector<mlir::Type, 1> resultTypes;

  if (!getVectorizedResultTypes(args, expectedArgRanks, scalarizedResultTypes,
                                resultTypes)) {
    emitVectorizationError(call);
    return std::nullopt;
  }

  assert(resultTypes.size() == 1);

  mlir::Value result =
      builder().create<DerOp>(loc(call.getLocation()), resultTypes[0], args[0]);

  return Reference::ssa(builder(), result);
}

std::optional<Results> CallLowerer::diagonal(const ast::bmodelica::Call &call) {
  assert(
      call.getCallee()->cast<ast::bmodelica::ComponentReference>()->getName() ==
      "diagonal");

  constexpr unsigned int expectedNumArgs = 1;
  if (call.getNumOfArguments() != expectedNumArgs) {
    emitErrorNumArguments("diagonal", call.getLocation(),
                          call.getNumOfArguments(), expectedNumArgs);
    return std::nullopt;
  }

  llvm::SmallVector<mlir::Value, 1> args;
  if (!lowerBuiltInFunctionArgs(call, args)) {
    return std::nullopt;
  }

  llvm::SmallVector<int64_t, 2> shape(2, mlir::ShapedType::kDynamic);

  auto resultType = mlir::RankedTensorType::get(
      shape, IntegerType::get(builder().getContext()));

  mlir::Value result = builder().create<DiagonalOp>(loc(call.getLocation()),
                                                    resultType, args[0]);

  return Reference::ssa(builder(), result);
}

std::optional<Results> CallLowerer::div(const ast::bmodelica::Call &call) {
  assert(
      call.getCallee()->cast<ast::bmodelica::ComponentReference>()->getName() ==
      "div");

  constexpr unsigned int expectedNumArgs = 2;
  if (call.getNumOfArguments() != expectedNumArgs) {
    emitErrorNumArguments("div", call.getLocation(), call.getNumOfArguments(),
                          expectedNumArgs);
    return std::nullopt;
  }

  llvm::SmallVector<mlir::Value, 2> args;
  if (!lowerBuiltInFunctionArgs(call, args)) {
    return std::nullopt;
  }

  mlir::Type resultType = IntegerType::get(builder().getContext());

  if (mlir::isa<RealType>(args[0].getType()) ||
      mlir::isa<RealType>(args[1].getType())) {
    resultType = RealType::get(builder().getContext());
  }

  mlir::Value result = builder().create<DivTruncOp>(
      loc(call.getLocation()), resultType, args[0], args[1]);

  return Reference::ssa(builder(), result);
}

std::optional<Results> CallLowerer::exp(const ast::bmodelica::Call &call) {
  assert(
      call.getCallee()->cast<ast::bmodelica::ComponentReference>()->getName() ==
      "exp");

  constexpr unsigned int expectedNumArgs = 1;
  if (call.getNumOfArguments() != expectedNumArgs) {
    emitErrorNumArguments("exp", call.getLocation(), call.getNumOfArguments(),
                          expectedNumArgs);
    return std::nullopt;
  }

  llvm::SmallVector<mlir::Value, 1> args;
  if (!lowerBuiltInFunctionArgs(call, args)) {
    return std::nullopt;
  }

  llvm::SmallVector<int64_t, 1> expectedArgRanks;
  expectedArgRanks.push_back(0);

  llvm::SmallVector<mlir::Type, 1> scalarizedResultTypes;
  scalarizedResultTypes.push_back(RealType::get(builder().getContext()));

  llvm::SmallVector<mlir::Type, 1> resultTypes;

  if (!getVectorizedResultTypes(args, expectedArgRanks, scalarizedResultTypes,
                                resultTypes)) {
    emitVectorizationError(call);
    return std::nullopt;
  }

  assert(resultTypes.size() == 1);

  mlir::Value result =
      builder().create<ExpOp>(loc(call.getLocation()), resultTypes[0], args[0]);

  return Reference::ssa(builder(), result);
}

std::optional<Results> CallLowerer::fill(const ast::bmodelica::Call &call) {
  assert(
      call.getCallee()->cast<ast::bmodelica::ComponentReference>()->getName() ==
      "fill");

  constexpr unsigned int minExpectedNumArgs = 1;
  if (call.getNumOfArguments() < minExpectedNumArgs) {
    emitErrorNumArgumentsRange("fill", call.getLocation(),
                               call.getNumOfArguments(), minExpectedNumArgs);
    return std::nullopt;
  }

  if (!verifyOnlyPositionalArgs(call)) {
    return std::nullopt;
  }

  std::optional<mlir::Value> value =
      lowerArg(*call.getArgument(0)
                    ->cast<ast::bmodelica::ExpressionFunctionArgument>()
                    ->getExpression());
  if (!value) {
    return std::nullopt;
  }

  if (!mlir::bmodelica::isScalar(value->getType())) {
    mlir::emitError(loc(call.getLocation()))
        << "'fill' supports only scalar values";

    return std::nullopt;
  }

  llvm::SmallVector<int64_t, 1> shape;

  for (size_t i = 1, e = call.getNumOfArguments(); i < e; ++i) {
    const ast::bmodelica::Expression *arg =
        call.getArgument(i)
            ->cast<ast::bmodelica::ExpressionFunctionArgument>()
            ->getExpression();

    const auto *size = arg->dyn_cast<ast::bmodelica::Constant>();

    if (!size || (!size->holds<int64_t>() && !size->holds<bool>())) {
      mlir::emitError(loc(arg->getLocation()))
          << "the sizes given to 'fill' must be Integer literals";

      return std::nullopt;
    }

    shape.push_back(size->as<int64_t>());
  }

  auto resultType = mlir::RankedTensorType::get(shape, value->getType());

  mlir::Value result =
      builder().create<FillOp>(loc(call.getLocation()), resultType, *value);

  return Reference::ssa(builder(), result);
}

std::optional<Results> CallLowerer::floor(const ast::bmodelica::Call &call) {
  assert(
      call.getCallee()->cast<ast::bmodelica::ComponentReference>()->getName() ==
      "floor");

  constexpr unsigned int expectedNumArgs = 1;
  if (call.getNumOfArguments() != expectedNumArgs) {
    emitErrorNumArguments("floor", call.getLocation(), call.getNumOfArguments(),
                          expectedNumArgs);
    return std::nullopt;
  }

  llvm::SmallVector<mlir::Value, 1> args;
  if (!lowerBuiltInFunctionArgs(call, args)) {
    return std::nullopt;
  }

  llvm::SmallVector<int64_t, 1> expectedArgRanks;
  expectedArgRanks.push_back(0);

  llvm::SmallVector<mlir::Type, 1> scalarizedResultTypes;
  scalarizedResultTypes.push_back(RealType::get(builder().getContext()));

  llvm::SmallVector<mlir::Type, 1> resultTypes;

  if (!getVectorizedResultTypes(args, expectedArgRanks, scalarizedResultTypes,
                                resultTypes)) {
    emitVectorizationError(call);
    return std::nullopt;
  }

  assert(resultTypes.size() == 1);

  mlir::Value result = builder().create<FloorOp>(loc(call.getLocation()),
                                                 resultTypes[0], args[0]);

  return Reference::ssa(builder(), result);
}

std::optional<Results> CallLowerer::identity(const ast::bmodelica::Call &call) {
  assert(
      call.getCallee()->cast<ast::bmodelica::ComponentReference>()->getName() ==
      "identity");

  constexpr unsigned int expectedNumArgs = 1;
  if (call.getNumOfArguments() != expectedNumArgs) {
    emitErrorNumArguments("identity", call.getLocation(),
                          call.getNumOfArguments(), expectedNumArgs);
    return std::nullopt;
  }

  llvm::SmallVector<mlir::Value, 1> args;
  if (!lowerBuiltInFunctionArgs(call, args)) {
    return std::nullopt;
  }

  llvm::SmallVector<int64_t, 2> shape(2, mlir::ShapedType::kDynamic);

  auto resultType = mlir::RankedTensorType::get(
      shape, IntegerType::get(builder().getContext()));

  mlir::Value result = builder().create<IdentityOp>(loc(call.getLocation()),
                                                    resultType, args[0]);

  return Reference::ssa(builder(), result);
}

std::optional<Results> CallLowerer::integer(const ast::bmodelica::Call &call) {
  assert(
      call.getCallee()->cast<ast::bmodelica::ComponentReference>()->getName() ==
      "integer");

  constexpr unsigned int expectedNumArgs = 1;
  if (call.getNumOfArguments() != expectedNumArgs) {
    emitErrorNumArguments("integer", call.getLocation(),
                          call.getNumOfArguments(), expectedNumArgs);
    return std::nullopt;
  }
  llvm::SmallVector<mlir::Value, 1> args;
  if (!lowerBuiltInFunctionArgs(call, args)) {
    return std::nullopt;
  }

  llvm::SmallVector<int64_t, 1> expectedArgRanks;
  expectedArgRanks.push_back(0);

  llvm::SmallVector<mlir::Type, 1> scalarizedResultTypes;
  scalarizedResultTypes.push_back(IntegerType::get(builder().getContext()));

  llvm::SmallVector<mlir::Type, 1> resultTypes;

  if (!getVectorizedResultTypes(args, expectedArgRanks, scalarizedResultTypes,
                                resultTypes)) {
    emitVectorizationError(call);
    return std::nullopt;
  }

  assert(resultTypes.size() == 1);

  mlir::Value result = builder().create<IntegerOp>(loc(call.getLocation()),
                                                   resultTypes[0], args[0]);

  return Reference::ssa(builder(), result);
}

std::optional<Results> CallLowerer::linspace(const ast::bmodelica::Call &call) {
  assert(
      call.getCallee()->cast<ast::bmodelica::ComponentReference>()->getName() ==
      "linspace");

  constexpr unsigned int expectedNumArgs = 3;
  if (call.getNumOfArguments() != expectedNumArgs) {
    emitErrorNumArguments("linspace", call.getLocation(),
                          call.getNumOfArguments(), expectedNumArgs);
    return std::nullopt;
  }

  llvm::SmallVector<mlir::Value, 3> args;
  if (!lowerBuiltInFunctionArgs(call, args)) {
    return std::nullopt;
  }

  auto resultType = mlir::RankedTensorType::get(
      mlir::ShapedType::kDynamic, RealType::get(builder().getContext()));

  mlir::Value result = builder().create<LinspaceOp>(
      loc(call.getLocation()), resultType, args[0], args[1], args[2]);

  return Reference::ssa(builder(), result);
}

std::optional<Results> CallLowerer::log(const ast::bmodelica::Call &call) {
  assert(
      call.getCallee()->cast<ast::bmodelica::ComponentReference>()->getName() ==
      "log");

  constexpr unsigned int expectedNumArgs = 1;
  if (call.getNumOfArguments() != expectedNumArgs) {
    emitErrorNumArguments("log", call.getLocation(), call.getNumOfArguments(),
                          expectedNumArgs);
    return std::nullopt;
  }

  llvm::SmallVector<mlir::Value, 1> args;
  if (!lowerBuiltInFunctionArgs(call, args)) {
    return std::nullopt;
  }

  llvm::SmallVector<int64_t, 1> expectedArgRanks;
  expectedArgRanks.push_back(0);

  llvm::SmallVector<mlir::Type, 1> scalarizedResultTypes;
  scalarizedResultTypes.push_back(RealType::get(builder().getContext()));

  llvm::SmallVector<mlir::Type, 1> resultTypes;

  if (!getVectorizedResultTypes(args, expectedArgRanks, scalarizedResultTypes,
                                resultTypes)) {
    emitVectorizationError(call);
    return std::nullopt;
  }

  assert(resultTypes.size() == 1);

  mlir::Value result =
      builder().create<LogOp>(loc(call.getLocation()), resultTypes[0], args[0]);

  return Reference::ssa(builder(), result);
}

std::optional<Results> CallLowerer::log10(const ast::bmodelica::Call &call) {
  assert(
      call.getCallee()->cast<ast::bmodelica::ComponentReference>()->getName() ==
      "log10");

  constexpr unsigned int expectedNumArgs = 1;
  if (call.getNumOfArguments() != expectedNumArgs) {
    emitErrorNumArguments("log10", call.getLocation(), call.getNumOfArguments(),
                          expectedNumArgs);
    return std::nullopt;
  }

  llvm::SmallVector<mlir::Value, 1> args;
  if (!lowerBuiltInFunctionArgs(call, args)) {
    return std::nullopt;
  }

  llvm::SmallVector<int64_t, 1> expectedArgRanks;
  expectedArgRanks.push_back(0);

  llvm::SmallVector<mlir::Type, 1> scalarizedResultTypes;
  scalarizedResultTypes.push_back(RealType::get(builder().getContext()));

  llvm::SmallVector<mlir::Type, 1> resultTypes;

  if (!getVectorizedResultTypes(args, expectedArgRanks, scalarizedResultTypes,
                                resultTypes)) {
    emitVectorizationError(call);
    return std::nullopt;
  }

  assert(resultTypes.size() == 1);

  mlir::Value result = builder().create<Log10Op>(loc(call.getLocation()),
                                                 resultTypes[0], args[0]);

  return Reference::ssa(builder(), result);
}

std::optional<Results> CallLowerer::max(const ast::bmodelica::Call &call) {
  assert(
      call.getCallee()->cast<ast::bmodelica::ComponentReference>()->getName() ==
      "max");

  size_t numOfArguments = call.getNumOfArguments();
  constexpr unsigned int minExpectedNumArgs = 1;
  constexpr unsigned int maxExpectedNumArgs = 2;
  if (numOfArguments < minExpectedNumArgs ||
      numOfArguments > maxExpectedNumArgs) {
    emitErrorNumArgumentsRange("max", call.getLocation(),
                               call.getNumOfArguments(), minExpectedNumArgs,
                               maxExpectedNumArgs);
    return std::nullopt;
  }

  if (numOfArguments == 1) {
    if (call.getArgument(0)->isa<ast::bmodelica::ReductionFunctionArgument>()) {
      return maxReduction(call);
    }

    return maxArray(call);
  }

  return maxScalars(call);
}

std::optional<Results> CallLowerer::maxArray(const ast::bmodelica::Call &call) {
  assert(call.getNumOfArguments() == 1);

  llvm::SmallVector<mlir::Value, 1> args;
  if (!lowerBuiltInFunctionArgs(call, args)) {
    return std::nullopt;
  }

  if (!verifyArgIsArray(call, args[0])) {
    return std::nullopt;
  }

  mlir::Type resultType =
      mlir::cast<mlir::ShapedType>(args[0].getType()).getElementType();

  mlir::Value result =
      builder().create<MaxOp>(loc(call.getLocation()), resultType, args);

  return Reference::ssa(builder(), result);
}

std::optional<Results>
CallLowerer::maxReduction(const ast::bmodelica::Call &call) {
  return reduction(call, "max");
}

std::optional<Results>
CallLowerer::maxScalars(const ast::bmodelica::Call &call) {
  constexpr unsigned int expectedNumArgs = 2;
  if (call.getNumOfArguments() != expectedNumArgs) {
    emitErrorNumArguments("max", call.getLocation(), call.getNumOfArguments(),
                          expectedNumArgs);
    return std::nullopt;
  }

  llvm::SmallVector<mlir::Value, 2> args;
  if (!lowerBuiltInFunctionArgs(call, args)) {
    return std::nullopt;
  }

  if (!verifyResultTypeInferable<MaxOp>(loc(call.getLocation()), args, "max")) {
    return std::nullopt;
  }

  mlir::Value result = builder().create<MaxOp>(loc(call.getLocation()), args);

  return Reference::ssa(builder(), result);
}

std::optional<Results> CallLowerer::min(const ast::bmodelica::Call &call) {
  assert(
      call.getCallee()->cast<ast::bmodelica::ComponentReference>()->getName() ==
      "min");

  size_t numOfArguments = call.getNumOfArguments();
  constexpr unsigned int minExpectedNumArgs = 1;
  constexpr unsigned int maxExpectedNumArgs = 2;
  if (numOfArguments < minExpectedNumArgs ||
      numOfArguments > maxExpectedNumArgs) {
    emitErrorNumArgumentsRange("min", call.getLocation(),
                               call.getNumOfArguments(), minExpectedNumArgs,
                               maxExpectedNumArgs);
    return std::nullopt;
  }

  if (numOfArguments == 1) {
    if (call.getArgument(0)->isa<ast::bmodelica::ReductionFunctionArgument>()) {
      return minReduction(call);
    }

    return minArray(call);
  }

  return minScalars(call);
}

std::optional<Results> CallLowerer::minArray(const ast::bmodelica::Call &call) {
  assert(call.getNumOfArguments() == 1);

  llvm::SmallVector<mlir::Value, 1> args;
  if (!lowerBuiltInFunctionArgs(call, args)) {
    return std::nullopt;
  }

  if (!verifyArgIsArray(call, args[0])) {
    return std::nullopt;
  }

  mlir::Type resultType =
      mlir::cast<mlir::ShapedType>(args[0].getType()).getElementType();

  mlir::Value result =
      builder().create<MinOp>(loc(call.getLocation()), resultType, args);

  return Reference::ssa(builder(), result);
}

std::optional<Results>
CallLowerer::minReduction(const ast::bmodelica::Call &call) {
  return reduction(call, "min");
}

std::optional<Results>
CallLowerer::minScalars(const ast::bmodelica::Call &call) {
  constexpr unsigned int expectedNumArgs = 2;
  if (call.getNumOfArguments() != expectedNumArgs) {
    emitErrorNumArguments("min", call.getLocation(), call.getNumOfArguments(),
                          expectedNumArgs);
    return std::nullopt;
  }

  llvm::SmallVector<mlir::Value, 2> args;
  if (!lowerBuiltInFunctionArgs(call, args)) {
    return std::nullopt;
  }

  if (!verifyResultTypeInferable<MinOp>(loc(call.getLocation()), args, "min")) {
    return std::nullopt;
  }

  mlir::Value result = builder().create<MinOp>(loc(call.getLocation()), args);

  return Reference::ssa(builder(), result);
}

std::optional<Results> CallLowerer::mod(const ast::bmodelica::Call &call) {
  assert(
      call.getCallee()->cast<ast::bmodelica::ComponentReference>()->getName() ==
      "mod");

  constexpr unsigned int expectedNumArgs = 2;
  if (call.getNumOfArguments() != expectedNumArgs) {
    emitErrorNumArguments("mod", call.getLocation(), call.getNumOfArguments(),
                          expectedNumArgs);
    return std::nullopt;
  }

  llvm::SmallVector<mlir::Value, 2> args;
  if (!lowerBuiltInFunctionArgs(call, args)) {
    return std::nullopt;
  }

  mlir::Type resultType = IntegerType::get(builder().getContext());

  if (mlir::isa<RealType>(args[0].getType()) ||
      mlir::isa<RealType>(args[1].getType())) {
    resultType = RealType::get(builder().getContext());
  }

  mlir::Value result =
      builder().create<ModOp>(loc(call.getLocation()), resultType, args);

  return Reference::ssa(builder(), result);
}

std::optional<Results> CallLowerer::ndims(const ast::bmodelica::Call &call) {
  assert(
      call.getCallee()->cast<ast::bmodelica::ComponentReference>()->getName() ==
      "ndims");

  constexpr unsigned int expectedNumArgs = 1;
  if (call.getNumOfArguments() != expectedNumArgs) {
    emitErrorNumArguments("ndims", call.getLocation(), call.getNumOfArguments(),
                          expectedNumArgs);
    return std::nullopt;
  }

  llvm::SmallVector<mlir::Value, 1> args;
  if (!lowerBuiltInFunctionArgs(call, args)) {
    return std::nullopt;
  }

  auto resultType = IntegerType::get(builder().getContext());

  mlir::Value result =
      builder().create<NDimsOp>(loc(call.getLocation()), resultType, args[0]);

  return Reference::ssa(builder(), result);
}

std::optional<Results> CallLowerer::ones(const ast::bmodelica::Call &call) {
  assert(
      call.getCallee()->cast<ast::bmodelica::ComponentReference>()->getName() ==
      "ones");

  constexpr unsigned int minExpectedNumArgs = 1;
  if (call.getNumOfArguments() < minExpectedNumArgs) {
    emitErrorNumArgumentsRange("ones", call.getLocation(),
                               call.getNumOfArguments(), minExpectedNumArgs);
    return std::nullopt;
  }

  llvm::SmallVector<mlir::Value, 1> args;
  if (!lowerBuiltInFunctionArgs(call, args)) {
    return std::nullopt;
  }

  llvm::SmallVector<int64_t, 1> shape(args.size(), mlir::ShapedType::kDynamic);

  auto resultType = mlir::RankedTensorType::get(
      shape, IntegerType::get(builder().getContext()));

  mlir::Value result =
      builder().create<OnesOp>(loc(call.getLocation()), resultType, args);

  return Reference::ssa(builder(), result);
}

std::optional<Results> CallLowerer::product(const ast::bmodelica::Call &call) {
  assert(
      call.getCallee()->cast<ast::bmodelica::ComponentReference>()->getName() ==
      "product");

  constexpr unsigned int expectedNumArgs = 1;
  if (call.getNumOfArguments() != expectedNumArgs) {
    emitErrorNumArguments("product", call.getLocation(),
                          call.getNumOfArguments(), expectedNumArgs);
    return std::nullopt;
  }

  if (call.getArgument(0)->isa<ast::bmodelica::ReductionFunctionArgument>()) {
    return productReduction(call);
  }

  return productArray(call);
}

std::optional<Results>
CallLowerer::productArray(const ast::bmodelica::Call &call) {
  constexpr unsigned int expectedNumArgs = 1;
  if (call.getNumOfArguments() != expectedNumArgs) {
    emitErrorNumArguments("product", call.getLocation(),
                          call.getNumOfArguments(), expectedNumArgs);
    return std::nullopt;
  }

  llvm::SmallVector<mlir::Value, 1> args;
  if (!lowerBuiltInFunctionArgs(call, args)) {
    return std::nullopt;
  }

  if (!verifyArgIsArray(call, args[0])) {
    return std::nullopt;
  }

  auto argShapedType = mlir::cast<mlir::ShapedType>(args[0].getType());
  mlir::Type resultType = argShapedType.getElementType();

  mlir::Value result =
      builder().create<ProductOp>(loc(call.getLocation()), resultType, args[0]);

  return Reference::ssa(builder(), result);
}

std::optional<Results>
CallLowerer::productReduction(const ast::bmodelica::Call &call) {
  return reduction(call, "mul");
}

std::optional<Results> CallLowerer::rem(const ast::bmodelica::Call &call) {
  assert(
      call.getCallee()->cast<ast::bmodelica::ComponentReference>()->getName() ==
      "rem");

  constexpr unsigned int expectedNumArgs = 2;
  if (call.getNumOfArguments() != expectedNumArgs) {
    emitErrorNumArguments("rem", call.getLocation(), call.getNumOfArguments(),
                          expectedNumArgs);
    return std::nullopt;
  }

  llvm::SmallVector<mlir::Value, 2> args;
  if (!lowerBuiltInFunctionArgs(call, args)) {
    return std::nullopt;
  }

  mlir::Type resultType = IntegerType::get(builder().getContext());

  if (mlir::isa<RealType>(args[0].getType()) ||
      mlir::isa<RealType>(args[1].getType())) {
    resultType = RealType::get(builder().getContext());
  }

  mlir::Value result =
      builder().create<RemOp>(loc(call.getLocation()), resultType, args);

  return Reference::ssa(builder(), result);
}

std::optional<Results> CallLowerer::sign(const ast::bmodelica::Call &call) {
  assert(
      call.getCallee()->cast<ast::bmodelica::ComponentReference>()->getName() ==
      "sign");

  constexpr unsigned int expectedNumArgs = 1;
  if (call.getNumOfArguments() != expectedNumArgs) {
    emitErrorNumArguments("sign", call.getLocation(), call.getNumOfArguments(),
                          expectedNumArgs);
    return std::nullopt;
  }

  llvm::SmallVector<mlir::Value, 1> args;
  if (!lowerBuiltInFunctionArgs(call, args)) {
    return std::nullopt;
  }

  auto resultType = IntegerType::get(builder().getContext());

  mlir::Value result =
      builder().create<SignOp>(loc(call.getLocation()), resultType, args[0]);

  return Reference::ssa(builder(), result);
}

std::optional<Results> CallLowerer::sin(const ast::bmodelica::Call &call) {
  assert(
      call.getCallee()->cast<ast::bmodelica::ComponentReference>()->getName() ==
      "sin");

  constexpr unsigned int expectedNumArgs = 1;
  if (call.getNumOfArguments() != expectedNumArgs) {
    emitErrorNumArguments("sin", call.getLocation(), call.getNumOfArguments(),
                          expectedNumArgs);
    return std::nullopt;
  }

  llvm::SmallVector<mlir::Value, 1> args;
  if (!lowerBuiltInFunctionArgs(call, args)) {
    return std::nullopt;
  }

  llvm::SmallVector<int64_t, 1> expectedArgRanks;
  expectedArgRanks.push_back(0);

  llvm::SmallVector<mlir::Type, 1> scalarizedResultTypes;
  scalarizedResultTypes.push_back(RealType::get(builder().getContext()));

  llvm::SmallVector<mlir::Type, 1> resultTypes;

  if (!getVectorizedResultTypes(args, expectedArgRanks, scalarizedResultTypes,
                                resultTypes)) {
    emitVectorizationError(call);
    return std::nullopt;
  }

  assert(resultTypes.size() == 1);

  mlir::Value result =
      builder().create<SinOp>(loc(call.getLocation()), resultTypes[0], args[0]);

  return Reference::ssa(builder(), result);
}

std::optional<Results> CallLowerer::sinh(const ast::bmodelica::Call &call) {
  assert(
      call.getCallee()->cast<ast::bmodelica::ComponentReference>()->getName() ==
      "sinh");

  constexpr unsigned int expectedNumArgs = 1;
  if (call.getNumOfArguments() != expectedNumArgs) {
    emitErrorNumArguments("sinh", call.getLocation(), call.getNumOfArguments(),
                          expectedNumArgs);
    return std::nullopt;
  }

  llvm::SmallVector<mlir::Value, 1> args;
  if (!lowerBuiltInFunctionArgs(call, args)) {
    return std::nullopt;
  }

  llvm::SmallVector<int64_t, 1> expectedArgRanks;
  expectedArgRanks.push_back(0);

  llvm::SmallVector<mlir::Type, 1> scalarizedResultTypes;
  scalarizedResultTypes.push_back(RealType::get(builder().getContext()));

  llvm::SmallVector<mlir::Type, 1> resultTypes;

  if (!getVectorizedResultTypes(args, expectedArgRanks, scalarizedResultTypes,
                                resultTypes)) {
    emitVectorizationError(call);
    return std::nullopt;
  }

  assert(resultTypes.size() == 1);

  mlir::Value result = builder().create<SinhOp>(loc(call.getLocation()),
                                                resultTypes[0], args[0]);

  return Reference::ssa(builder(), result);
}

std::optional<Results> CallLowerer::size(const ast::bmodelica::Call &call) {
  assert(
      call.getCallee()->cast<ast::bmodelica::ComponentReference>()->getName() ==
      "size");

  size_t numOfArguments = call.getNumOfArguments();
  constexpr unsigned int minExpectedNumArgs = 1;
  constexpr unsigned int maxExpectedNumArgs = 2;
  if (numOfArguments < minExpectedNumArgs ||
      numOfArguments > maxExpectedNumArgs) {
    emitErrorNumArgumentsRange("size", call.getLocation(),
                               call.getNumOfArguments(), minExpectedNumArgs,
                               maxExpectedNumArgs);
    return std::nullopt;
  }

  llvm::SmallVector<mlir::Value, 2> args;
  if (!lowerBuiltInFunctionArgs(call, args)) {
    return std::nullopt;
  }

  if (args.size() == 1) {
    if (!verifyArgIsArray(call, args[0])) {
      return std::nullopt;
    }

    mlir::Type resultType = mlir::RankedTensorType::get(
        mlir::cast<mlir::ShapedType>(args[0].getType()).getRank(),
        IntegerType::get(builder().getContext()));

    mlir::Value result =
        builder().create<SizeOp>(loc(call.getLocation()), resultType, args);

    return Reference::ssa(builder(), result);
  }

  mlir::Type resultType = IntegerType::get(builder().getContext());

  mlir::Value oneValue = builder().create<ConstantOp>(
      args[1].getLoc(), IntegerAttr::get(builder().getContext(), 1));

  mlir::Value index = builder().create<SubOp>(
      args[1].getLoc(), builder().getIndexType(), args[1], oneValue);

  mlir::Value result = builder().create<SizeOp>(loc(call.getLocation()),
                                                resultType, args[0], index);

  return Reference::ssa(builder(), result);
}

std::optional<Results> CallLowerer::sqrt(const ast::bmodelica::Call &call) {
  assert(
      call.getCallee()->cast<ast::bmodelica::ComponentReference>()->getName() ==
      "sqrt");

  constexpr unsigned int expectedNumArgs = 1;
  if (call.getNumOfArguments() != expectedNumArgs) {
    emitErrorNumArguments("sqrt", call.getLocation(), call.getNumOfArguments(),
                          expectedNumArgs);
    return std::nullopt;
  }

  llvm::SmallVector<mlir::Value, 1> args;
  if (!lowerBuiltInFunctionArgs(call, args)) {
    return std::nullopt;
  }

  llvm::SmallVector<int64_t, 1> expectedArgRanks;
  expectedArgRanks.push_back(0);

  llvm::SmallVector<mlir::Type, 1> scalarizedResultTypes;
  scalarizedResultTypes.push_back(RealType::get(builder().getContext()));

  llvm::SmallVector<mlir::Type, 1> resultTypes;

  if (!getVectorizedResultTypes(args, expectedArgRanks, scalarizedResultTypes,
                                resultTypes)) {
    emitVectorizationError(call);
    return std::nullopt;
  }

  assert(resultTypes.size() == 1);

  mlir::Value result = builder().create<SqrtOp>(loc(call.getLocation()),
                                                resultTypes[0], args[0]);

  return Reference::ssa(builder(), result);
}

std::optional<Results> CallLowerer::sum(const ast::bmodelica::Call &call) {
  assert(
      call.getCallee()->cast<ast::bmodelica::ComponentReference>()->getName() ==
      "sum");

  constexpr unsigned int expectedNumArgs = 1;
  if (call.getNumOfArguments() != expectedNumArgs) {
    emitErrorNumArguments("sum", call.getLocation(), call.getNumOfArguments(),
                          expectedNumArgs);
    return std::nullopt;
  }

  if (call.getArgument(0)->isa<ast::bmodelica::ReductionFunctionArgument>()) {
    return sumReduction(call);
  }

  return sumArray(call);
}

std::optional<Results> CallLowerer::sumArray(const ast::bmodelica::Call &call) {
  constexpr unsigned int expectedNumArgs = 1;
  if (call.getNumOfArguments() != expectedNumArgs) {
    emitErrorNumArguments("sum", call.getLocation(), call.getNumOfArguments(),
                          expectedNumArgs);
    return std::nullopt;
  }

  llvm::SmallVector<mlir::Value, 1> args;
  if (!lowerBuiltInFunctionArgs(call, args)) {
    return std::nullopt;
  }

  if (!verifyArgIsArray(call, args[0])) {
    return std::nullopt;
  }

  auto argShapedType = mlir::cast<mlir::ShapedType>(args[0].getType());
  mlir::Type resultType = argShapedType.getElementType();

  mlir::Value result =
      builder().create<SumOp>(loc(call.getLocation()), resultType, args[0]);

  return Reference::ssa(builder(), result);
}

std::optional<Results>
CallLowerer::sumReduction(const ast::bmodelica::Call &call) {
  return reduction(call, "add");
}

std::optional<Results>
CallLowerer::symmetric(const ast::bmodelica::Call &call) {
  assert(
      call.getCallee()->cast<ast::bmodelica::ComponentReference>()->getName() ==
      "symmetric");

  constexpr unsigned int expectedNumArgs = 1;
  if (call.getNumOfArguments() != expectedNumArgs) {
    emitErrorNumArguments("symmetric", call.getLocation(),
                          call.getNumOfArguments(), expectedNumArgs);
    return std::nullopt;
  }

  llvm::SmallVector<mlir::Value, 1> args;
  if (!lowerBuiltInFunctionArgs(call, args)) {
    return std::nullopt;
  }

  if (!verifyArgIsArray(call, args[0], 2)) {
    return std::nullopt;
  }

  mlir::Type resultType = args[0].getType();

  mlir::Value result = builder().create<SymmetricOp>(loc(call.getLocation()),
                                                     resultType, args[0]);

  return Reference::ssa(builder(), result);
}

std::optional<Results> CallLowerer::tan(const ast::bmodelica::Call &call) {
  assert(
      call.getCallee()->cast<ast::bmodelica::ComponentReference>()->getName() ==
      "tan");

  constexpr unsigned int expectedNumArgs = 1;
  if (call.getNumOfArguments() != expectedNumArgs) {
    emitErrorNumArguments("tan", call.getLocation(), call.getNumOfArguments(),
                          expectedNumArgs);
    return std::nullopt;
  }

  llvm::SmallVector<mlir::Value, 1> args;
  if (!lowerBuiltInFunctionArgs(call, args)) {
    return std::nullopt;
  }

  llvm::SmallVector<int64_t, 1> expectedArgRanks;
  expectedArgRanks.push_back(0);

  llvm::SmallVector<mlir::Type, 1> scalarizedResultTypes;
  scalarizedResultTypes.push_back(RealType::get(builder().getContext()));

  llvm::SmallVector<mlir::Type, 1> resultTypes;

  if (!getVectorizedResultTypes(args, expectedArgRanks, scalarizedResultTypes,
                                resultTypes)) {
    emitVectorizationError(call);
    return std::nullopt;
  }

  assert(resultTypes.size() == 1);

  mlir::Value result =
      builder().create<TanOp>(loc(call.getLocation()), resultTypes[0], args[0]);

  return Reference::ssa(builder(), result);
}

std::optional<Results> CallLowerer::tanh(const ast::bmodelica::Call &call) {
  assert(
      call.getCallee()->cast<ast::bmodelica::ComponentReference>()->getName() ==
      "tanh");

  constexpr unsigned int expectedNumArgs = 1;
  if (call.getNumOfArguments() != expectedNumArgs) {
    emitErrorNumArguments("tanh", call.getLocation(), call.getNumOfArguments(),
                          expectedNumArgs);
    return std::nullopt;
  }

  llvm::SmallVector<mlir::Value, 1> args;
  if (!lowerBuiltInFunctionArgs(call, args)) {
    return std::nullopt;
  }

  llvm::SmallVector<int64_t, 1> expectedArgRanks;
  expectedArgRanks.push_back(0);

  llvm::SmallVector<mlir::Type, 1> scalarizedResultTypes;
  scalarizedResultTypes.push_back(RealType::get(builder().getContext()));

  llvm::SmallVector<mlir::Type, 1> resultTypes;

  if (!getVectorizedResultTypes(args, expectedArgRanks, scalarizedResultTypes,
                                resultTypes)) {
    emitVectorizationError(call);
    return std::nullopt;
  }

  assert(resultTypes.size() == 1);

  mlir::Value result = builder().create<TanhOp>(loc(call.getLocation()),
                                                resultTypes[0], args[0]);

  return Reference::ssa(builder(), result);
}

std::optional<Results>
CallLowerer::transpose(const ast::bmodelica::Call &call) {
  assert(
      call.getCallee()->cast<ast::bmodelica::ComponentReference>()->getName() ==
      "transpose");

  constexpr unsigned int expectedNumArgs = 1;
  if (call.getNumOfArguments() != expectedNumArgs) {
    emitErrorNumArguments("transpose", call.getLocation(),
                          call.getNumOfArguments(), expectedNumArgs);
    return std::nullopt;
  }

  llvm::SmallVector<mlir::Value, 1> args;
  if (!lowerBuiltInFunctionArgs(call, args)) {
    return std::nullopt;
  }

  if (!verifyArgIsArray(call, args[0], 2)) {
    return std::nullopt;
  }

  llvm::SmallVector<int64_t, 2> shape;
  auto argShapedType = mlir::cast<mlir::ShapedType>(args[0].getType());
  shape.push_back(argShapedType.getDimSize(1));
  shape.push_back(argShapedType.getDimSize(0));

  auto resultType =
      mlir::RankedTensorType::get(shape, argShapedType.getElementType());

  mlir::Value result = builder().create<TransposeOp>(loc(call.getLocation()),
                                                     resultType, args[0]);

  return Reference::ssa(builder(), result);
}

std::optional<Results> CallLowerer::zeros(const ast::bmodelica::Call &call) {
  assert(
      call.getCallee()->cast<ast::bmodelica::ComponentReference>()->getName() ==
      "zeros");

  constexpr unsigned int minExpectedNumArgs = 1;
  if (call.getNumOfArguments() < minExpectedNumArgs) {
    emitErrorNumArgumentsRange("zeros", call.getLocation(),
                               call.getNumOfArguments(), minExpectedNumArgs);
    return std::nullopt;
  }

  llvm::SmallVector<mlir::Value, 1> args;
  if (!lowerBuiltInFunctionArgs(call, args)) {
    return std::nullopt;
  }

  llvm::SmallVector<int64_t, 1> shape(args.size(), mlir::ShapedType::kDynamic);

  auto resultType = mlir::RankedTensorType::get(
      shape, IntegerType::get(builder().getContext()));

  mlir::Value result =
      builder().create<ZerosOp>(loc(call.getLocation()), resultType, args);

  return Reference::ssa(builder(), result);
}

std::optional<Results>
CallLowerer::builtinAssert(const ast::bmodelica::Call &call) {
  assert(
      call.getCallee()->cast<ast::bmodelica::ComponentReference>()->getName() ==
      "assert");

  size_t numOfArguments = call.getNumOfArguments();
  constexpr size_t minExpectedNumArgs = 2;
  constexpr size_t maxExpectedNumArgs = 3;

  if (numOfArguments < minExpectedNumArgs ||
      numOfArguments > maxExpectedNumArgs) {
    emitErrorNumArgumentsRange("assert", call.getLocation(),
                               call.getNumOfArguments(), minExpectedNumArgs,
                               maxExpectedNumArgs);
    return std::nullopt;
  }

  if (!verifyOnlyPositionalArgs(call)) {
    return std::nullopt;
  }

  auto parseAssertionLevelFn = [](llvm::StringRef level) -> AssertionLevel {
    if (!level.starts_with("AssertionLevel.")) {
      return AssertionLevel::Error;
    }

    level = level.drop_front(15);

    if (level == "warning") {
      return AssertionLevel::Warning;
    }

    if (level == "error") {
      return AssertionLevel::Error;
    }

    return AssertionLevel::Error;
  };

  AssertionLevel assertionLevel = AssertionLevel::Error;

  if (call.getNumOfArguments() == 3) {
    const ast::bmodelica::FunctionArgument *levelArg = call.getArgument(2);

    if (const auto *expressionArg =
            levelArg->dyn_cast<ast::bmodelica::ExpressionFunctionArgument>()) {

      const auto *expr = expressionArg->getExpression()
                             ->dyn_cast<ast::bmodelica::ComponentReference>();

      if (!expr) {
        mlir::emitError(loc(levelArg->getLocation()))
            << "the level of an assertion must be AssertionLevel.error or "
               "AssertionLevel.warning";

        return std::nullopt;
      }

      assertionLevel = parseAssertionLevelFn(expr->getName());
    }
  }

  auto *messageArg =
      call.getArgument(1)->cast<ast::bmodelica::ExpressionFunctionArgument>();

  const auto *message =
      messageArg->getExpression()->dyn_cast<ast::bmodelica::Constant>();

  if (!message) {
    mlir::emitError(loc(messageArg->getLocation()))
        << "the message of an assertion must be a literal";

    return std::nullopt;
  }

  auto messageStr = message->as<std::string>();

  // Create the operation.
  auto assertOp = builder().create<AssertOp>(loc(call.getLocation()),
                                             messageStr, assertionLevel);

  mlir::OpBuilder::InsertionGuard guard(builder());
  builder().createBlock(&assertOp.getConditionRegion());

  // Lower the condition.
  auto *conditionArg =
      call.getArgument(0)->cast<ast::bmodelica::ExpressionFunctionArgument>();

  std::optional<mlir::Value> conditionValue =
      lowerSingleValue(*conditionArg->getExpression());

  if (!conditionValue) {
    return std::nullopt;
  }

  mlir::Value condition = *conditionValue;

  if (!mlir::isa<BooleanType>(condition.getType())) {
    condition = builder().create<CastOp>(
        condition.getLoc(), BooleanType::get(builder().getContext()),
        condition);
  }

  builder().create<YieldOp>(assertOp.getLoc(), condition);
  return Results();
}

std::optional<Results> CallLowerer::reduction(const ast::bmodelica::Call &call,
                                              llvm::StringRef action) {
  assert(call.getNumOfArguments() == 1);

  mlir::Type resultType = RealType::get(builder().getContext());

  auto *reductionArg =
      call.getArgument(0)->cast<ast::bmodelica::ReductionFunctionArgument>();

  // Lower the iteration ranges.
  llvm::SmallVector<mlir::Value, 3> iterables;

  for (size_t i = 0, e = reductionArg->getNumOfForIndices(); i < e; ++i) {
    const ast::bmodelica::ForIndex *index = reductionArg->getForIndex(i);

    if (!index->hasExpression()) {
      mlir::emitError(loc(index->getLocation()))
          << "the iterator '" << index->getName()
          << "' must have a range, as implicit ones are not supported";

      return std::nullopt;
    }

    std::optional<mlir::Value> iterable =
        lowerSingleValue(*index->getExpression());

    if (!iterable) {
      return std::nullopt;
    }

    if (!mlir::isa<IterableTypeInterface>(iterable->getType())) {
      mlir::emitError(loc(index->getExpression()->getLocation()))
          << "can't iterate over a value of type " << iterable->getType();

      return std::nullopt;
    }

    iterables.push_back(*iterable);
  }

  // Create the operation.
  auto reductionOp = builder().create<ReductionOp>(
      loc(call.getLocation()), resultType, action, iterables);

  mlir::OpBuilder::InsertionGuard guard(builder());

  builder().setInsertionPointToStart(
      reductionOp.createExpressionBlock(builder()));

  // Map the induction variables.
  assert(reductionArg->getNumOfForIndices() ==
         reductionOp.getInductions().size());

  ScopedSymbolTable::Scope scope(getScopedSymbolTable());

  for (size_t i = 0, e = reductionArg->getNumOfForIndices(); i < e; ++i) {
    insertVariable(reductionArg->getForIndex(i)->getName(),
                   Reference::ssa(builder(), reductionOp.getInductions()[i]));
  }

  // Lower the expression.
  std::optional<mlir::Value> expressionValue =
      lowerSingleValue(*reductionArg->getExpression());

  if (!expressionValue) {
    return std::nullopt;
  }

  mlir::Value result = *expressionValue;

  if (result.getType() != resultType) {
    result = builder().create<CastOp>(result.getLoc(), resultType, result);
  }

  builder().create<YieldOp>(result.getLoc(), result);
  return Reference::ssa(builder(), reductionOp.getResult());
}
} // namespace marco::codegen::lowering::bmodelica
