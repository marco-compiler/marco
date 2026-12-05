#include "marco/Import/Modelica/CallLowerer.h"
#include "marco/Import/Modelica/BuiltinCallLowerer.h"

using namespace ::marco;
using namespace ::marco::ast::modelica;
using namespace ::marco::import::modelica;
using namespace ::mlir::modelica;

namespace marco::import::modelica {
CallLowerer::CallLowerer(BridgeInterface *bridge) : Lowerer(bridge) {}

mlir::FailureOr<llvm::SmallVector<mlir::Value>>
CallLowerer::lower(const Call &call) {
  if (auto builtin = lowerBuiltinCall(call)) {
    return *builtin;
  }

  mlir::Location location = loc(call);
  Name name = call.getCallee()->getName();

  for (const ComponentReference::Part &part : call.getCallee()->getParts()) {
    if (!part.subscripts.empty()) {
      return emitError(location, "subscripted function names are not "
                                 "supported");
    }
  }

  auto element = getClassTree().lookup(getScope(), name);

  if (!element) {
    llvm::SmallVector<std::string> candidates;
    getClassTree().collectVisibleClassNames(getScope(), candidates);

    for (llvm::StringRef builtin :
         BuiltinCallLowerer::getBuiltinFunctionNames()) {
      candidates.push_back(builtin.str());
    }

    return emitError(location, "unknown function '" + name.toString() + "'" +
                                   getSuggestion(name.toString(), candidates));
  }

  if (!element->isClass()) {
    return emitError(location, "'" + name.toString() + "' is not a function");
  }

  ClassNode *classNode = element->classNode;
  ClassNode *base = followAliases(classNode);

  if (!call.getIterators().empty()) {
    return emitError(location, "iterators can be used only with reductions "
                               "and array constructors");
  }

  // Conversion from Integer to enumeration.
  if (base && base->isEnumeration()) {
    if (call.getArguments().size() != 1 || !call.getNamedArguments().empty()) {
      return emitError(location, "enumeration conversions require exactly "
                                 "one argument");
    }

    auto argument = lowerExpression(*call.getArguments()[0]);
    auto enumType = getClassType(base, location);

    if (mlir::failed(argument) || mlir::failed(enumType)) {
      return mlir::failure();
    }

    mlir::Type type = getValueType(getShape(argument->getType()), *enumType);

    return llvm::SmallVector<mlir::Value>{
        builder()
            .create<IntegerToEnumOp>(location, type, *argument)
            .getResult()};
  }

  if (!base || !base->getDefinition()) {
    return emitError(location, "'" + name.toString() + "' is not a function");
  }

  llvm::SmallVector<mlir::Type> resultTypes;

  // The class whose inputs and outputs are the ones of the function.
  ClassNode *signature = classNode;

  switch (base->getDefinition()->getRestriction()) {
  case ClassRestriction::Function:
  case ClassRestriction::OperatorFunction: {
    // The partial derivatives of functions have the inputs and the outputs
    // of the functions they derive.
    auto derived = getDerivedFunction(classNode);

    if (!derived) {
      return emitError(location, llvm::toString(derived.takeError()));
    }

    signature = *derived;
    auto types = getFunctionResultTypes(signature, location);

    if (mlir::failed(types)) {
      return mlir::failure();
    }

    resultTypes = std::move(*types);
    break;
  }

  case ClassRestriction::Class:
    if (!isExternalObject(base)) {
      return emitError(location, "'" + name.toString() + "' is not a function");
    }

    // Constructor of an external object.
    [[fallthrough]];

  case ClassRestriction::Record:
  case ClassRestriction::OperatorRecord: {
    // Record constructor.
    auto type = getClassType(base, location);

    if (mlir::failed(type)) {
      return mlir::failure();
    }

    resultTypes.push_back(*type);
    break;
  }

  default:
    return emitError(location, "'" + name.toString() + "' is not a function");
  }

  llvm::SmallVector<mlir::Value> args;
  llvm::SmallVector<llvm::StringRef> argNames;

  // The calls to operator records use their overloaded constructors, if any.
  llvm::SmallVector<ClassNode *> constructors;

  if (base->getDefinition()->getRestriction() ==
      ClassRestriction::OperatorRecord) {
    constructors = getClassTree().getOperatorFunctions(base, "'constructor'");
  }

  for (const Child<Expression> &argument : call.getArguments()) {
    auto value = lowerExpression(*argument);

    if (mlir::failed(value)) {
      return mlir::failure();
    }

    args.push_back(*value);
  }

  for (const Child<NamedArgument> &argument : call.getNamedArguments()) {
    auto value = lowerExpression(*argument->getValue());

    if (mlir::failed(value)) {
      return mlir::failure();
    }

    args.push_back(*value);
    argNames.push_back(argument->getName());
  }

  if (!constructors.empty()) {
    auto constructor = llvm::find_if(constructors, [&](ClassNode *function) {
      return matchesInputs(function, args, argNames);
    });

    if (constructor == constructors.end()) {
      return emitError(location, "no constructor of '" + base->getPathString() +
                                     "' matches the arguments");
    }

    auto types = getFunctionResultTypes(*constructor, location);

    if (mlir::failed(types)) {
      return mlir::failure();
    }

    auto callOp = builder().create<CallOp>(
        location, *types, getAbsoluteSymbolRef(*constructor), args,
        argNames.empty() ? nullptr : builder().getStrArrayAttr(argNames));

    return llvm::SmallVector<mlir::Value>(callOp.getResults());
  }

  // Automatic vectorization: arguments having more
  // dimensions than the corresponding inputs are iterated over, and the
  // results gain their leading dimensions.
  if (base->getDefinition()->getRestriction() == ClassRestriction::Function ||
      base->getDefinition()->getRestriction() ==
          ClassRestriction::OperatorFunction) {
    llvm::SmallVector<Element> components;
    getClassTree().collectComponents(signature, components);

    llvm::SmallVector<Element> inputs;

    for (const Element &component : components) {
      if (component.clause->getTypePrefix().causality ==
          ast::modelica::Causality::Input) {
        inputs.push_back(component);
      }
    }

    std::optional<llvm::SmallVector<int64_t>> foreachShape;

    for (auto [index, arg] : llvm::enumerate(args)) {
      const Element *input = nullptr;

      if (index < call.getArguments().size()) {
        if (index < inputs.size()) {
          input = &inputs[index];
        }
      } else {
        llvm::StringRef argName = argNames[index - call.getArguments().size()];

        for (const Element &candidate : inputs) {
          if (candidate.declaration->getName() == argName) {
            input = &candidate;
          }
        }
      }

      if (!input) {
        continue;
      }

      auto inputType = getComponentType(*input);

      if (mlir::failed(inputType)) {
        return mlir::failure();
      }

      llvm::ArrayRef<int64_t> argShape = getShape(arg.getType());
      size_t inputRank = getShape(*inputType).size();

      if (argShape.size() <= inputRank) {
        continue;
      }

      llvm::SmallVector<int64_t> shape(
          argShape.take_front(argShape.size() - inputRank));

      if (foreachShape && foreachShape->size() != shape.size()) {
        return emitError(location, "the vectorized arguments have different "
                                   "numbers of dimensions");
      }

      foreachShape = shape;
    }

    if (foreachShape) {
      for (mlir::Type &type : resultTypes) {
        llvm::SmallVector<int64_t> shape(*foreachShape);
        llvm::append_range(shape, getShape(type));
        type = getValueType(shape, mlir::getElementTypeOrSelf(type));
      }
    }
  }

  auto callOp = builder().create<CallOp>(
      location, resultTypes, getSymbolRef(name), args,
      argNames.empty() ? nullptr : builder().getStrArrayAttr(argNames));

  return llvm::SmallVector<mlir::Value>(callOp.getResults());
}

bool CallLowerer::isExternalObject(ClassNode *classNode) {
  llvm::SmallPtrSet<ClassNode *, 8> visited;
  llvm::SmallVector<ClassNode *> worklist = {classNode};

  while (!worklist.empty()) {
    ClassNode *current = worklist.pop_back_val();

    if (!current || !visited.insert(current).second) {
      continue;
    }

    if (current->getPredefined() == PredefinedClass::ExternalObject) {
      return true;
    }

    llvm::append_range(worklist, getClassTree().getBaseClasses(current));
  }

  return false;
}

mlir::FailureOr<llvm::SmallVector<mlir::Type>>
CallLowerer::getFunctionResultTypes(ClassNode *function,
                                    mlir::Location location) {
  llvm::SmallVector<Element> components;
  getClassTree().collectComponents(function, components);

  llvm::SmallVector<mlir::Type> types;

  for (const Element &component : components) {
    if (component.clause->getTypePrefix().causality !=
        ast::modelica::Causality::Output) {
      continue;
    }

    auto type = getComponentType(component);

    if (mlir::failed(type)) {
      return mlir::failure();
    }

    types.push_back(*type);
  }

  return types;
}

bool CallLowerer::matchesInputs(ClassNode *function, mlir::ValueRange args,
                                llvm::ArrayRef<llvm::StringRef> argNames) {
  llvm::SmallVector<Element> components;
  getClassTree().collectComponents(function, components);
  llvm::SmallVector<Element> inputs;

  for (const Element &component : components) {
    if (component.clause->getTypePrefix().causality ==
        ast::modelica::Causality::Input) {
      inputs.push_back(component);
    }
  }

  size_t numPositional = args.size() - argNames.size();

  if (numPositional > inputs.size()) {
    return false;
  }

  auto matches = [&](mlir::Value arg, const Element &input) {
    auto inputType = getComponentType(input);

    if (mlir::failed(inputType)) {
      return false;
    }

    ClassNode *argClass = getObjectClass(arg.getType());
    ClassNode *inputClass = getObjectClass(*inputType);

    if (argClass || inputClass) {
      return argClass == inputClass &&
             getShape(arg.getType()) == getShape(*inputType);
    }

    return mlir::modelica::isCoercibleTo(arg.getType(), *inputType);
  };

  llvm::SmallVector<bool> given(inputs.size(), false);

  for (size_t i = 0; i < numPositional; ++i) {
    if (!matches(args[i], inputs[i])) {
      return false;
    }

    given[i] = true;
  }

  for (auto [arg, argName] :
       llvm::zip_equal(args.drop_front(numPositional), argNames)) {
    auto it = llvm::find_if(inputs, [&](const Element &input) {
      return input.declaration->getName() == argName;
    });

    if (it == inputs.end() || !matches(arg, *it)) {
      return false;
    }

    given[std::distance(inputs.begin(), it)] = true;
  }

  // The inputs without arguments must have default values.
  for (auto [input, isGiven] : llvm::zip_equal(inputs, given)) {
    if (!isGiven && !input.declaration->getModification()) {
      return false;
    }
  }

  return true;
}

mlir::FailureOr<std::optional<mlir::Value>>
CallLowerer::lowerOverloadedOperator(llvm::StringRef name,
                                     mlir::ValueRange operands,
                                     mlir::Location location) {
  // The operator records of the operands, in order.
  llvm::SmallVector<ClassNode *> records;

  for (mlir::Value operand : operands) {
    ClassNode *record = getObjectClass(operand.getType());

    if (!record) {
      continue;
    }

    ClassNode *base = getClassTree().getShortClassBase(record);

    while (base) {
      record = base;
      base = getClassTree().getShortClassBase(record);
    }

    const auto *definition = record->getDefinition();

    if (!definition || definition->getRestriction() !=
                           ast::modelica::ClassRestriction::OperatorRecord) {
      return emitError(location, "'" + record->getPathString() +
                                     "' is not an operator record, and thus "
                                     "doesn't support the operator " +
                                     name);
    }

    if (!llvm::is_contained(records, record)) {
      records.push_back(record);
    }
  }

  if (records.empty()) {
    return std::optional<mlir::Value>();
  }

  // Arrays of records are operated element by element, by an array
  // constructor iterating over the indices. The last iterator varies along
  // the outermost dimension.
  llvm::SmallVector<int64_t> shape;
  size_t numArrays = 0;

  for (mlir::Value operand : operands) {
    llvm::ArrayRef<int64_t> operandShape = getShape(operand.getType());

    if (operandShape.empty()) {
      continue;
    }

    if (numArrays++ != 0 && llvm::ArrayRef<int64_t>(shape) != operandShape) {
      return emitError(location, "the operands of the operator " + name +
                                     " have different shapes");
    }

    shape.assign(operandShape.begin(), operandShape.end());
  }

  if (!shape.empty()) {
    if (numArrays > 1 && (name == "'*'" || name == "'/'" || name == "'^'")) {
      return emitError(location, "the operator " + name +
                                     " can't be applied to two arrays of "
                                     "records");
    }

    mlir::MLIRContext *context = builder().getContext();
    llvm::SmallVector<mlir::Value> ranges;

    for (int64_t size : llvm::reverse(shape)) {
      mlir::Value from = builder().create<ConstantOp>(
          location, mlir::modelica::IntegerAttr::get(context, 1));

      mlir::Value to = builder().create<ConstantOp>(
          location, mlir::modelica::IntegerAttr::get(context, size));

      ranges.push_back(builder().create<RangeOp>(
          location,
          mlir::RankedTensorType::get({size}, IntegerType::get(context)), from,
          to, mlir::Value()));
    }

    auto arrayForOp =
        builder().create<ArrayForOp>(location, builder().getNoneType(), ranges);

    mlir::Block *body = &arrayForOp.getBody().emplaceBlock();

    for (size_t i = 0; i < ranges.size(); ++i) {
      body->addArgument(IntegerType::get(context), location);
    }

    mlir::OpBuilder::InsertionGuard guard(builder());
    builder().setInsertionPointToStart(body);
    llvm::SmallVector<mlir::Value> elements;

    for (mlir::Value operand : operands) {
      if (getShape(operand.getType()).empty()) {
        elements.push_back(operand);
        continue;
      }

      llvm::SmallVector<mlir::Value> indices;

      for (size_t dim = 0; dim < shape.size(); ++dim) {
        auto index = toZeroBasedIndex(
            body->getArgument(ranges.size() - 1 - dim), location);

        if (mlir::failed(index)) {
          return mlir::failure();
        }

        indices.push_back(*index);
      }

      llvm::SmallVector<bool> colons(indices.size(), false);

      elements.push_back(builder().create<SubscriptOp>(
          location, mlir::getElementTypeOrSelf(operand.getType()), operand,
          indices, builder().getDenseBoolArrayAttr(colons)));
    }

    auto element = lowerOverloadedOperator(name, elements, location);

    if (mlir::failed(element)) {
      return mlir::failure();
    }

    builder().create<YieldOp>(location, **element);

    arrayForOp.getResult().setType(getValueType(shape, (*element)->getType()));

    return std::optional<mlir::Value>(arrayForOp.getResult());
  }

  auto emitCall = [&](ClassNode *function,
                      mlir::ValueRange args) -> mlir::FailureOr<mlir::Value> {
    auto resultTypes = getFunctionResultTypes(function, location);

    if (mlir::failed(resultTypes)) {
      return mlir::failure();
    }

    if (resultTypes->empty()) {
      return emitError(location, "the function '" + function->getPathString() +
                                     "' of the operator " + name +
                                     " has no outputs");
    }

    auto callOp = builder().create<CallOp>(
        location, mlir::TypeRange(resultTypes->front()),
        getAbsoluteSymbolRef(function), args, nullptr);

    return callOp.getResult(0);
  };

  auto tryOperands = [&](mlir::ValueRange args) -> ClassNode * {
    for (ClassNode *record : records) {
      for (ClassNode *function :
           getClassTree().getOperatorFunctions(record, name)) {
        if (matchesInputs(function, args, {})) {
          return function;
        }
      }
    }

    return nullptr;
  };

  if (ClassNode *function = tryOperands(operands)) {
    auto result = emitCall(function, operands);

    if (mlir::failed(result)) {
      return mlir::failure();
    }

    return std::optional<mlir::Value>(*result);
  }

  // The operands that are not records are converted by the overloaded
  // constructors of the records.
  for (ClassNode *record : records) {
    llvm::SmallVector<ClassNode *> constructors =
        getClassTree().getOperatorFunctions(record, "'constructor'");

    llvm::SmallVector<mlir::Value> converted;
    bool convertible = true;

    for (mlir::Value operand : operands) {
      if (getObjectClass(operand.getType())) {
        converted.push_back(operand);
        continue;
      }

      auto constructor = llvm::find_if(constructors, [&](ClassNode *function) {
        return matchesInputs(function, operand, {});
      });

      if (constructor == constructors.end()) {
        convertible = false;
        break;
      }

      auto value = emitCall(*constructor, operand);

      if (mlir::failed(value)) {
        return mlir::failure();
      }

      converted.push_back(*value);
    }

    if (!convertible) {
      continue;
    }

    if (ClassNode *function = tryOperands(converted)) {
      auto result = emitCall(function, converted);

      if (mlir::failed(result)) {
        return mlir::failure();
      }

      return std::optional<mlir::Value>(*result);
    }
  }

  return emitError(location, "no function of the operator " + name +
                                 " matches the operands");
}
} // namespace marco::import::modelica
