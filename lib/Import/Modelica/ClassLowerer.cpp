#include "marco/Import/Modelica/ClassLowerer.h"
#include "llvm/ADT/ScopeExit.h"

using namespace ::marco;
using namespace ::marco::ast::modelica;
using namespace ::marco::import::modelica;
using namespace ::mlir::modelica;

namespace marco::import::modelica {
ClassLowerer::ClassLowerer(BridgeInterface *bridge) : Lowerer(bridge) {}

template <typename Op>
void ClassLowerer::setElementPrefixes(Op op, const ElementPrefixes &prefixes,
                                      bool isEach) {
  op.setAccess(prefixes.isProtected ? Access::Protected : Access::Public);
  op.setRedeclare(prefixes.isRedeclare);
  op.setEach(isEach);
  op.setFinal(prefixes.isFinal);
  op.setInner(prefixes.isInner);
  op.setOuter(prefixes.isOuter);
  op.setReplaceable(prefixes.isReplaceable);
}

template <typename Op>
Op ClassLowerer::createRestrictedClassOp(mlir::Location location,
                                         const ClassDefinition &definition,
                                         const ElementPrefixes &prefixes,
                                         bool isEach) {
  auto op = builder().create<Op>(location, definition.getName());
  setElementPrefixes(op, prefixes, isEach);
  op.setEncapsulated(definition.isEncapsulated());
  op.setPartial(definition.isPartial());
  return op;
}

ClassInterface ClassLowerer::createClassOp(mlir::Location location,
                                           const ClassDefinition &definition,
                                           const ElementPrefixes &prefixes,
                                           bool isEach) {
  ClassRestriction restriction = definition.getRestriction();

  switch (restriction) {
  case ClassRestriction::Class:
    return createRestrictedClassOp<ClassOp>(location, definition, prefixes,
                                            isEach);

  case ClassRestriction::Model:
    return createRestrictedClassOp<ModelOp>(location, definition, prefixes,
                                            isEach);

  case ClassRestriction::Block:
    return createRestrictedClassOp<BlockOp>(location, definition, prefixes,
                                            isEach);

  case ClassRestriction::Record:
  case ClassRestriction::OperatorRecord: {
    auto op = createRestrictedClassOp<RecordOp>(location, definition, prefixes,
                                                isEach);

    op.setIsOperator(restriction == ClassRestriction::OperatorRecord);
    return op;
  }

  case ClassRestriction::Connector:
  case ClassRestriction::ExpandableConnector: {
    auto op = createRestrictedClassOp<ConnectorOp>(location, definition,
                                                   prefixes, isEach);

    op.setExpandable(restriction == ClassRestriction::ExpandableConnector);
    return op;
  }

  case ClassRestriction::Type:
    return createRestrictedClassOp<TypeOp>(location, definition, prefixes,
                                           isEach);

  case ClassRestriction::Package:
    return createRestrictedClassOp<PackageOp>(location, definition, prefixes,
                                              isEach);

  case ClassRestriction::Function:
  case ClassRestriction::OperatorFunction: {
    auto op = createRestrictedClassOp<FunctionOp>(location, definition,
                                                  prefixes, isEach);

    op.setIsOperator(restriction == ClassRestriction::OperatorFunction);
    op.setImpure(definition.getPurity() == Purity::Impure);
    return op;
  }

  case ClassRestriction::Operator:
    return createRestrictedClassOp<OperatorOp>(location, definition, prefixes,
                                               isEach);
  }

  llvm_unreachable("Unknown class restriction");
  return nullptr;
}

void ClassLowerer::lowerClass(ClassNode *classNode) {
  const ClassDefinition *definition = classNode->getDefinition();
  mlir::OpBuilder::InsertionGuard guard(builder());
  ClassNode *previousScope = getScope();
  setScope(classNode);

  // Errors are reported by the lowering of the class, which is omitted from
  // the output.
  (void)lowerClassDefinition(*definition, classNode, classNode,
                             definition->getPrefixes(), false,
                             definition->getConstrainingClause());

  setScope(previousScope);
}

mlir::LogicalResult
ClassLowerer::verifyFunctionAnnotation(mlir::DictionaryAttr annotation,
                                       ClassNode *classNode,
                                       mlir::Location location) {
  // derivative = f, or derivative(order = n) = f.
  if (mlir::Attribute derivative = annotation.get("derivative")) {
    auto dictionary = mlir::dyn_cast<mlir::DictionaryAttr>(derivative);

    if (!mlir::isa_and_nonnull<mlir::SymbolRefAttr>(
            dictionary ? dictionary.get("$value") : derivative)) {
      return emitError(location, "'derivative' must be the name of a function");
    }

    if (mlir::Attribute order =
            dictionary ? dictionary.get("order") : mlir::Attribute()) {
      auto orderAttr = mlir::dyn_cast<mlir::IntegerAttr>(order);

      if (!orderAttr || orderAttr.getInt() <= 0) {
        return emitError(location, "the order of a derivative must be a "
                                   "positive Integer literal");
      }
    }
  }

  // inverse(u = f(...), ...), whose arguments are components of the
  // function.
  if (mlir::Attribute inverse = annotation.get("inverse")) {
    auto inverses = mlir::dyn_cast<mlir::DictionaryAttr>(inverse);

    if (!inverses) {
      return emitError(location, "'inverse' must list the inverse functions");
    }

    llvm::SmallVector<Element> components;
    getClassTree().collectComponents(classNode, components);

    auto isComponent = [&](mlir::Attribute attr) {
      auto name = mlir::dyn_cast<mlir::FlatSymbolRefAttr>(attr);

      return name && llvm::any_of(components, [&](const Element &component) {
               return component.declaration->getName() == name.getValue();
             });
    };

    for (mlir::NamedAttribute entry : inverses) {
      auto call = mlir::dyn_cast<mlir::DictionaryAttr>(entry.getValue());

      if (!call || !call.get("$call")) {
        return emitError(location, "an inverse must be a call to a function");
      }

      if (!isComponent(mlir::FlatSymbolRefAttr::get(entry.getName()))) {
        return emitError(location, "the inverted variable '" +
                                       entry.getName().str() +
                                       "' must be an input of the function");
      }

      if (auto args = call.getAs<mlir::ArrayAttr>("$args")) {
        if (!llvm::all_of(args, isComponent)) {
          return emitError(location, "the arguments of an inverse must be "
                                     "inputs or outputs of the function");
        }
      }
    }
  }

  return mlir::success();
}

mlir::LogicalResult
ClassLowerer::lowerClassDefinition(const ClassDefinition &definition,
                                   ClassNode *classNode, ClassNode *classScope,
                                   const ElementPrefixes &prefixes, bool isEach,
                                   const ConstrainingClause *constraint) {
  mlir::Location location = loc(definition);
  mlir::OpBuilder::InsertionGuard guard(builder());
  ClassNode *previousScope = getScope();
  setScope(classScope);

  auto restoreScope = llvm::make_scope_exit([&]() { setScope(previousScope); });

  auto setDocumentation = [&](auto op) {
    if (!definition.getDescription().text.empty()) {
      op.setDescriptionAttr(
          builder().getStringAttr(definition.getDescription().text));
    }

    if (auto annotation =
            getAnnotation(definition.getDescription().annotation.get())) {
      op.setAnnotationAttr(annotation);
    }
  };

  // Enumerations.
  if (definition.getForm() == ClassDefinition::Form::Enumeration) {
    auto enumerationOp = createOp<EnumerationOp>(location, 1);
    enumerationOp.setSymNameAttr(builder().getStringAttr(definition.getName()));
    setElementPrefixes(enumerationOp, prefixes, isEach);
    enumerationOp.setUnspecified(definition.isUnspecifiedEnumeration());
    setDocumentation(enumerationOp);

    builder().setInsertionPointToStart(
        &enumerationOp.getBodyRegion().emplaceBlock());

    for (const Child<EnumerationLiteral> &literal :
         definition.getEnumerationLiterals()) {
      auto literalOp = createOp<EnumLiteralOp>(loc(*literal));
      literalOp.setSymNameAttr(builder().getStringAttr(literal->getName()));

      if (!literal->getDescription().text.empty()) {
        literalOp.setDescriptionAttr(
            builder().getStringAttr(literal->getDescription().text));
      }
    }

    if (mlir::failed(lowerConstrainingClause(constraint))) {
      enumerationOp.erase();
      return mlir::failure();
    }

    return mlir::success();
  }

  ClassInterface classOp =
      createClassOp(location, definition, prefixes, isEach);

  // The class is erased if the lowering of its body fails.
  auto eraseClass = llvm::make_scope_exit([&]() { classOp->erase(); });

  setDocumentation(classOp);

  if (mlir::DictionaryAttr annotation = classOp.getAnnotationAttr();
      annotation && mlir::isa<FunctionOp>(classOp.getOperation())) {
    if (mlir::Attribute value = annotation.get("Inline");
        value && !mlir::isa<mlir::BoolAttr>(value)) {
      return emitError(location,
                       "the 'Inline' annotation must be a Boolean literal");
    }

    if (mlir::failed(
            verifyFunctionAnnotation(annotation, classNode, location))) {
      return mlir::failure();
    }
  }

  builder().setInsertionPointToStart(classOp.getBody());

  switch (definition.getForm()) {
  case ClassDefinition::Form::Short: {
    classOp.setShortDefinition(true);

    auto extendsOp = createOp<ExtendsOp>(location, 2);
    extendsOp.setBaseClassAttr(getSymbolRef(definition.getBaseClass()));

    if (definition.getBasePrefix() == ast::modelica::Causality::Input) {
      extendsOp.setCausality(mlir::modelica::Causality::input);
    } else if (definition.getBasePrefix() == ast::modelica::Causality::Output) {
      extendsOp.setCausality(mlir::modelica::Causality::output);
    }

    if (const ClassModification *modification =
            definition.getClassModification()) {
      if (mlir::failed(lowerClassModification(
              *modification, extendsOp.getModificationRegion()))) {
        return mlir::failure();
      }
    }

    if (!definition.getSubscripts().empty()) {
      llvm::SmallVector<const Expression *> subscripts;

      for (const Child<Expression> &subscript : definition.getSubscripts()) {
        subscripts.push_back(subscript.get());
      }

      llvm::SmallVector<mlir::Attribute> dimensions;

      if (mlir::failed(lowerDimensions(subscripts, dimensions,
                                       extendsOp.getDimensionsRegion(),
                                       location))) {
        return mlir::failure();
      }

      extendsOp.setDimensionsAttr(builder().getArrayAttr(dimensions));
    }

    break;
  }

  case ClassDefinition::Form::Derivative: {
    auto functionOp = mlir::dyn_cast<FunctionOp>(classOp.getOperation());

    if (!functionOp) {
      return emitError(location, "derivative definitions must be functions");
    }

    // The chain of the derivative definitions must end with a function.
    if (auto derived = getDerivedFunction(classNode); !derived) {
      return emitError(location, llvm::toString(derived.takeError()));
    }

    functionOp.setDerivativeOfAttr(
        getSymbolRef(definition.getDerivedFunction()));

    llvm::SmallVector<llvm::StringRef> args;

    for (const std::string &arg : definition.getDerivativeArguments()) {
      args.push_back(arg);
    }

    functionOp.setDerivativeArgsAttr(builder().getStrArrayAttr(args));
    break;
  }

  case ClassDefinition::Form::Enumeration:
    llvm_unreachable("Enumerations are handled separately");

  case ClassDefinition::Form::ClassExtends: {
    classOp.setClassExtends(true);
    auto extendsOp = createOp<ExtendsOp>(location, 2);

    if (const ClassModification *modification =
            definition.getClassModification()) {
      if (mlir::failed(lowerClassModification(
              *modification, extendsOp.getModificationRegion()))) {
        return mlir::failure();
      }
    }

    [[fallthrough]];
  }

  case ClassDefinition::Form::Long:
    // The elements whose lowering fails are reported and omitted, so that
    // the failure doesn't affect the other elements and the nested classes.
    for (const Child<Node> &element : definition.getElements()) {
      (void)lowerElement(*element, classNode);
    }

    // Classes defined in other files through within-clauses
    // are not elements of the definition.
    if (classNode) {
      for (ClassNode *child : getNodes(classNode->getChildren())) {
        if (child->getDefinition()->getParent() != &definition &&
            child->getUsage() != ClassUsage::None) {
          lowerClass(child);
        }
      }
    }

    if (const ExternalClause *externalClause = definition.getExternalClause()) {
      (void)lower(*externalClause);
    }

    break;
  }

  if (mlir::failed(lowerConstrainingClause(constraint))) {
    return mlir::failure();
  }

  eraseClass.release();
  return mlir::success();
}

mlir::LogicalResult
ClassLowerer::lowerConstrainingClause(const ConstrainingClause *constraint) {
  if (!constraint) {
    return mlir::success();
  }

  auto constrainedBy = createOp<ConstrainedByOp>(loc(*constraint), 1);
  constrainedBy.setConstrainingClassAttr(
      getSymbolRef(constraint->getTypeSpecifier()));

  if (const ClassModification *modification =
          constraint->getClassModification()) {
    return lowerClassModification(*modification,
                                  constrainedBy.getModificationRegion());
  }

  return mlir::success();
}
} // namespace marco::import::modelica
