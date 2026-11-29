#include "marco/Codegen/Lowering/BaseModelica/StandardFunctionLowerer.h"

using namespace ::marco;
using namespace ::marco::codegen;
using namespace ::mlir::bmodelica;

namespace marco::codegen::lowering::bmodelica {
StandardFunctionLowerer::StandardFunctionLowerer(BridgeInterface *bridge)
    : Lowerer(bridge) {}

void StandardFunctionLowerer::declare(
    const ast::bmodelica::StandardFunction &function) {
  mlir::Location location = loc(function.getLocation());

  // Create the record operation.
  auto functionOp = builder().create<FunctionOp>(location, function.getName());

  mlir::OpBuilder::InsertionGuard guard(builder());

  builder().setInsertionPointToStart(
      builder().createBlock(&functionOp.getBodyRegion()));

  // Declare the inner classes.
  for (const auto &innerClassNode : function.getInnerClasses()) {
    declare(*innerClassNode->cast<ast::bmodelica::Class>());
  }
}

bool StandardFunctionLowerer::declareVariables(
    const ast::bmodelica::StandardFunction &function) {
  mlir::OpBuilder::InsertionGuard guard(builder());
  LookupScopeGuard lookupScopeGuard(&getContext());

  // Get the operation.
  auto functionOp = mlir::cast<FunctionOp>(getClass(function));
  pushLookupScope(functionOp);
  builder().setInsertionPointToEnd(functionOp.getBody());

  // Declare the variables.
  for (const auto &variable : function.getVariables()) {
    if (!declare(*variable->cast<ast::bmodelica::Member>())) {
      return false;
    }
  }

  // Declare the variables of inner classes.
  for (const auto &innerClassNode : function.getInnerClasses()) {
    if (!declareVariables(*innerClassNode->cast<ast::bmodelica::Class>())) {
      return false;
    }
  }

  return true;
}

bool StandardFunctionLowerer::lower(
    const ast::bmodelica::StandardFunction &function) {
  mlir::OpBuilder::InsertionGuard guard(builder());

  ScopedSymbolTable::Scope varScope(getScopedSymbolTable());
  LookupScopeGuard lookupScopeGuard(&getContext());

  // Get the operation.
  auto functionOp = mlir::cast<FunctionOp>(getClass(function));
  pushLookupScope(functionOp);
  builder().setInsertionPointToEnd(functionOp.getBody());

  // Map the variables.
  insertVariableBuiltIn("time",
                        Reference::time(builder(), builder().getUnknownLoc()));

  for (VariableOp variableOp : functionOp.getVariables()) {
    insertVariable(variableOp.getSymName(),
                   Reference::variable(builder(), variableOp));
  }

  // Lower the annotations.
  llvm::SmallVector<llvm::StringRef, 3> inputVarNames;

  for (VariableOp variable : functionOp.getVariables()) {
    if (variable.isInput()) {
      inputVarNames.emplace_back(variable.getName());
    }
  }

  llvm::SmallVector<llvm::StringRef, 1> outputVarNames;

  for (VariableOp variable : functionOp.getVariables()) {
    if (variable.isOutput()) {
      outputVarNames.emplace_back(variable.getName());
    }
  }

  if (function.hasAnnotation()) {
    const auto *annotation = function.getAnnotation();

    llvm::StringSet<> names;
    names.insert(inputVarNames.begin(), inputVarNames.end());
    names.insert(outputVarNames.begin(), outputVarNames.end());

    if (!validateAnnotation(*annotation, names)) {
      return false;
    }

    // Inline attribute.
    functionOp->setAttr(
        "inline",
        builder().getBoolAttr(function.getAnnotation()->getInlineProperty()));

    // Inverse functions attribute.
    auto inverseFunctionAnnotation = annotation->getInverseFunctionAnnotation();

    InverseFunctionsMap map;

    // Create a map of the function members indexes for faster retrieval.
    llvm::StringMap<unsigned int> indexes;

    for (const auto &name : llvm::enumerate(inputVarNames)) {
      indexes[name.value()] = name.index();
    }

    for (const auto &name : llvm::enumerate(outputVarNames)) {
      indexes[name.value()] = inputVarNames.size() + name.index();
    }

    mlir::StorageUniquer::StorageAllocator allocator;

    // Iterate over the input arguments and for each invertible one
    // add the function to the inverse map.
    for (const auto &arg : inputVarNames) {
      if (!inverseFunctionAnnotation.isInvertible(arg)) {
        continue;
      }

      auto inverseArgs = inverseFunctionAnnotation.getInverseArgs(arg);
      llvm::SmallVector<unsigned int, 3> permutation;

      for (const auto &inverseArg : inverseArgs) {
        assert(indexes.find(inverseArg) != indexes.end());
        permutation.push_back(indexes[inverseArg]);
      }

      map[indexes[arg]] = std::make_pair(
          inverseFunctionAnnotation.getInverseFunction(arg),
          allocator.copyInto(llvm::ArrayRef<unsigned int>(permutation)));
    }

    if (!map.empty()) {
      auto inverseFunctionAttribute =
          InverseFunctionsAttr::get(builder().getContext(), map);

      functionOp->setAttr("inverse", inverseFunctionAttribute);
    }

    if (annotation->hasDerivativeAnnotation()) {
      auto derivativeAnnotation = annotation->getDerivativeAnnotation();

      auto derivativeAttribute = FunctionDerivativeAttr::get(
          builder().getContext(), derivativeAnnotation.getName(),
          derivativeAnnotation.getOrder());

      functionOp.setDerivativeAttr(derivativeAttribute);
    }
  }

  // Create the default values for variables.
  for (const auto &variable : function.getVariables()) {
    if (!lowerVariableDefaultValue(*variable->cast<ast::bmodelica::Member>())) {
      return false;
    }
  }

  // Lower the body.
  if (!lowerClassBody(function)) {
    return false;
  }

  // Create the algorithms.
  for (const auto &algorithm : function.getAlgorithms()) {
    if (!lower(*algorithm->cast<ast::bmodelica::Algorithm>())) {
      return false;
    }
  }

  if (function.isExternal()) {
    if (function.hasExternalFunctionCall()) {
      if (!lowerExternalFunctionCall(function.getExternalLanguage(),
                                     *function.getExternalFunctionCall(),
                                     functionOp)) {
        return false;
      }
    } else {
      if (!createImplicitExternalFunctionCall(function)) {
        return false;
      }
    }
  }

  // Special handling of record constructors.
  if (isRecordConstructor(function)) {
    mlir::Location location = loc(function.getLocation());
    auto algorithmOp = builder().create<AlgorithmOp>(location);

    builder().createBlock(&algorithmOp.getBodyRegion());
    builder().setInsertionPointToStart(algorithmOp.getBody());

    llvm::SmallVector<mlir::Value, 3> args;
    llvm::SmallVector<VariableOp, 1> resultVariables;

    for (VariableOp variableOp : functionOp.getVariables()) {
      if (variableOp.isInput()) {
        args.push_back(builder().create<VariableGetOp>(location, variableOp));
      } else if (variableOp.isOutput()) {
        resultVariables.push_back(variableOp);
      }
    }

    if (resultVariables.size() != 1) {
      mlir::emitError(location) << "a record constructor must have one output";
      return false;
    }

    mlir::Value record = builder().create<RecordCreateOp>(
        location, resultVariables[0].getType().unwrap(), args);

    builder().create<VariableSetOp>(location, resultVariables[0], record);
    builder().setInsertionPointAfter(algorithmOp);
  }

  // Lower the inner classes.
  for (const auto &innerClassNode : function.getInnerClasses()) {
    if (!lower(*innerClassNode->cast<ast::bmodelica::Class>())) {
      return false;
    }
  }

  return true;
}

bool StandardFunctionLowerer::lowerVariableDefaultValue(
    const ast::bmodelica::Member &variable) {
  if (!variable.hasExpression()) {
    return true;
  }

  const ast::bmodelica::Expression *expression = variable.getExpression();

  mlir::Location expressionLoc = loc(expression->getLocation());

  auto defaultOp =
      builder().create<DefaultOp>(expressionLoc, variable.getName());

  mlir::OpBuilder::InsertionGuard guard(builder());
  mlir::Block *bodyBlock = builder().createBlock(&defaultOp.getBodyRegion());
  builder().setInsertionPointToStart(bodyBlock);

  auto loweredExpression = lowerSingleValue(*expression);
  if (!loweredExpression) {
    return false;
  }
  mlir::Value value = *loweredExpression;
  builder().create<YieldOp>(expressionLoc, value);
  return true;
}

bool StandardFunctionLowerer::validateAnnotation(
    const ast::bmodelica::Annotation &annotation,
    const llvm::StringSet<> &names) {
  namespace bm = ast::bmodelica;

  auto getValue =
      [](const bm::ElementModification *element) -> const bm::Expression * {
    if (!element->hasModification() ||
        !element->getModification()->hasExpression()) {
      return nullptr;
    }

    return element->getModification()->getExpression();
  };

  auto invalid = [&](const ast::ASTNode *node, llvm::StringRef message) {
    mlir::emitError(loc(node->getLocation())) << message;
    return false;
  };

  llvm::StringSet<> invertedNames;

  for (const auto &node : annotation.getProperties()->getArguments()) {
    const auto *element = node->cast<bm::ElementModification>();
    llvm::StringRef name = element->getName();

    if (name.equals_insensitive("inline") && element->hasModification()) {
      const bm::Expression *value = getValue(element);
      const auto *constant = value ? value->dyn_cast<bm::Constant>() : nullptr;

      if (!constant ||
          (!constant->holds<bool>() && !constant->holds<int64_t>())) {
        return invalid(element, "'Inline' must be a Boolean literal");
      }
    } else if (name == "derivative") {
      const bm::Expression *value = getValue(element);

      if (!value || !value->isa<bm::ComponentReference>()) {
        return invalid(element, "'derivative' must be the name of a function");
      }

      if (!element->getModification()->hasClassModification()) {
        continue;
      }

      for (const auto &argument :
           element->getModification()->getClassModification()->getArguments()) {
        const auto *option = argument->cast<bm::ElementModification>();

        if (option->getName() != "order") {
          continue;
        }

        const bm::Expression *order = getValue(option);
        const auto *constant =
            order ? order->dyn_cast<bm::Constant>() : nullptr;

        if (!constant || !constant->holds<int64_t>() ||
            constant->as<int64_t>() <= 0) {
          return invalid(option, "the order of a derivative must be a positive "
                                 "Integer literal");
        }
      }
    } else if (name.equals_insensitive("inverse")) {
      if (!element->hasModification() ||
          !element->getModification()->hasClassModification()) {
        return invalid(element, "'inverse' must list the inverse functions");
      }

      for (const auto &argument :
           element->getModification()->getClassModification()->getArguments()) {
        const auto *inverse = argument->cast<bm::ElementModification>();
        const bm::Expression *value = getValue(inverse);
        const auto *call = value ? value->dyn_cast<bm::Call>() : nullptr;

        if (!call) {
          return invalid(inverse, "an inverse must be a call to a function");
        }

        if (!invertedNames.insert(inverse->getName()).second) {
          return invalid(inverse, "multiple inverses for the same variable");
        }

        for (const auto &callArgument : call->getArguments()) {
          const auto *expressionArgument =
              callArgument->dyn_cast<bm::ExpressionFunctionArgument>();

          const auto *variable = expressionArgument
                                     ? expressionArgument->getExpression()
                                           ->dyn_cast<bm::ComponentReference>()
                                     : nullptr;

          if (!variable || !names.contains(variable->getName())) {
            return invalid(callArgument.get(),
                           "the arguments of an inverse must be inputs or "
                           "outputs of the function");
          }
        }
      }
    }
  }

  return true;
}

bool StandardFunctionLowerer::isRecordConstructor(
    const ast::bmodelica::StandardFunction &function) {
  return function.getName().contains("'constructor'");
}

bool StandardFunctionLowerer::lowerExternalFunctionCall(
    llvm::StringRef language,
    const ast::bmodelica::ExternalFunctionCall &externalFunctionCall,
    FunctionOp funcOp) {
  mlir::SymbolTable symbolTable(funcOp);

  auto algorithmOp =
      builder().create<AlgorithmOp>(loc(externalFunctionCall.getLocation()));

  builder().createBlock(&algorithmOp.getBodyRegion());
  llvm::SmallVector<mlir::Type> expectedResultTypes;

  if (externalFunctionCall.hasDestination()) {
    // Temporarily lower the destination as a read access to determine the type
    // needed for the result of the external function call.
    builder().setInsertionPointToStart(&algorithmOp.getBodyRegion().front());

    auto loweredDestination =
        lower(*externalFunctionCall.getDestination()
                   ->cast<ast::bmodelica::ComponentReference>());

    if (!loweredDestination) {
      return false;
    }

    expectedResultTypes.push_back(
        (*loweredDestination)[0]
            .get(loc(externalFunctionCall.getDestination()->getLocation()))
            .getType());

    algorithmOp.getBodyRegion().front().clear();
  }

  // Create the call to the external function.
  builder().setInsertionPointToStart(&algorithmOp.getBodyRegion().front());
  llvm::SmallVector<mlir::Value> callArgs;

  llvm::SmallVector<
      std::pair<ast::bmodelica::ComponentReference *, mlir::Value>>
      temporaryArrays;

  for (const auto &arg : externalFunctionCall.getArguments()) {
    if (auto componentReference =
            arg->dyn_cast<ast::bmodelica::ComponentReference>()) {
      // Special handling for protected and output variables, which can be
      // modified by the external function.
      auto variableOp = symbolTable.lookup<VariableOp>(
          componentReference->getElement(0)->getName());

      if (!variableOp) {
        emitUndeclaredVariableError(
            componentReference->getElement(0)->getName(),
            loc(componentReference->getLocation()));

        return false;
      }

      if (!variableOp.isInput() && variableOp.getType().isScalar()) {
        // Extract the previous value and store it into temporary memory.
        auto loweredArg = lower(*arg->cast<ast::bmodelica::Expression>());

        if (!loweredArg) {
          return false;
        }

        mlir::Value currentValue =
            (*loweredArg)[0].get((*loweredArg)[0].getLoc());

        auto allocOp = builder().create<ArrayAllocOp>(
            currentValue.getLoc(), ArrayType::get({}, currentValue.getType()),
            mlir::ValueRange());

        builder().create<StoreOp>(currentValue.getLoc(), currentValue, allocOp);
        callArgs.push_back(allocOp);
        temporaryArrays.emplace_back(componentReference, allocOp);
        continue;
      }
    }

    // Read-only argument.
    auto loweredArg = lower(*arg->cast<ast::bmodelica::Expression>());

    if (!loweredArg) {
      return false;
    }

    for (const auto &loweredArgResult : *loweredArg) {
      callArgs.push_back(loweredArgResult.get(loweredArgResult.getLoc()));
    }
  }

  // Create the call to the external function.
  auto callOp = builder().create<ExternalCallOp>(
      loc(externalFunctionCall.getLocation()), expectedResultTypes,
      externalFunctionCall.getCallee(), callArgs);

  callOp.setLanguage(language);

  // Copy the modified scalar arguments back to the original variable.
  for (auto &[componentRef, array] : temporaryArrays) {
    auto loweredDestination = lower(*componentRef);

    if (!loweredDestination) {
      return false;
    }

    mlir::Value loadedValue = builder().create<LoadOp>(array.getLoc(), array);

    if (!this->lowerAssignmentToComponentReference(
            loc(externalFunctionCall.getLocation()), *componentRef,
            loadedValue)) {
      return false;
    }
  }

  // Assign the result of the call to the left-hand side variable.
  if (externalFunctionCall.hasDestination()) {
    return this->lowerAssignmentToComponentReference(
        loc(externalFunctionCall.getLocation()),
        *externalFunctionCall.getDestination()
             ->cast<ast::bmodelica::ComponentReference>(),
        callOp.getResult(0));
  }

  return true;
}

bool StandardFunctionLowerer::createImplicitExternalFunctionCall(
    const ast::bmodelica::Function &function) {
  auto algorithmOp = builder().create<AlgorithmOp>(loc(function.getLocation()));

  builder().createBlock(&algorithmOp.getBodyRegion());
  llvm::SmallVector<mlir::Type> expectedResultTypes;

  // Temporarily lower the destination as a read access to determine the type
  // needed for the result of the external function call.
  builder().setInsertionPointToStart(&algorithmOp.getBodyRegion().front());

  for (const auto &variable : function.getVariables()) {
    if (variable->cast<ast::bmodelica::Member>()->isOutput()) {
      if (!expectedResultTypes.empty()) {
        // Multiple output variables are not supported for implicit external
        // function calls.
        emitError(loc(function.getLocation()))
            << "Functions with multiple output variables are not supported "
               "for implicit external function calls";

        return false;
      }

      expectedResultTypes.push_back(
          lookupVariable(variable->cast<ast::bmodelica::Member>()->getName())
              ->get(loc(variable->getLocation()))
              .getType());
    }
  }

  algorithmOp.getBodyRegion().front().clear();

  // Create the call to the external function.
  builder().setInsertionPointToStart(&algorithmOp.getBodyRegion().front());
  llvm::SmallVector<mlir::Value> callArgs;

  for (const auto &variable : function.getVariables()) {
    if (variable->cast<ast::bmodelica::Member>()->isOutput()) {
      continue;
    }

    auto variableRef =
        lookupVariable(variable->cast<ast::bmodelica::Member>()->getName());
    callArgs.push_back(variableRef->get(variableRef->getLoc()));
  }

  auto callOp = builder().create<ExternalCallOp>(loc(function.getLocation()),
                                                 expectedResultTypes,
                                                 function.getName(), callArgs);

  callOp.setLanguage(function.getExternalLanguage());
  ;

  for (const auto &variable : function.getVariables()) {
    if (variable->cast<ast::bmodelica::Member>()->isOutput()) {
      lookupVariable(variable->cast<ast::bmodelica::Member>()->getName())
          ->set(loc(variable->getLocation()), {}, callOp.getResult(0));
    }
  }

  return true;
}
} // namespace marco::codegen::lowering::bmodelica
