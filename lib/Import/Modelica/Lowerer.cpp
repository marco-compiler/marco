#include "marco/Import/Modelica/Lowerer.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/Support/Error.h"

using namespace ::marco;
using namespace ::marco::ast::modelica;
using namespace ::marco::import::modelica;
using namespace ::mlir::modelica;

namespace marco::import::modelica {
Lowerer::Lowerer(BridgeInterface *bridge) : bridge(bridge) {}

Lowerer::~Lowerer() = default;

LoweringContext &Lowerer::getContext() { return bridge->getContext(); }

//===---------------------------------------------------------------------===//
// Forwarded methods
//===---------------------------------------------------------------------===//

void Lowerer::lowerClass(ClassNode *classNode) {
  bridge->lowerClass(classNode);
}

mlir::LogicalResult Lowerer::lowerClassDefinition(
    const ast::modelica::ClassDefinition &definition, ClassNode *classNode,
    ClassNode *classScope, const ast::modelica::ElementPrefixes &prefixes,
    bool isEach, const ast::modelica::ConstrainingClause *constraint) {
  return bridge->lowerClassDefinition(definition, classNode, classScope,
                                      prefixes, isEach, constraint);
}

mlir::LogicalResult Lowerer::lowerElement(const ast::modelica::Node &element,
                                          ClassNode *classNode) {
  return bridge->lowerElement(element, classNode);
}

mlir::LogicalResult Lowerer::lower(const ast::modelica::ComponentClause &clause,
                                   ClassNode *classNode) {
  return bridge->lower(clause, classNode);
}

mlir::LogicalResult
Lowerer::lowerComponent(const ast::modelica::ComponentClause &clause,
                        const ast::modelica::ComponentDeclaration &declaration,
                        const ast::modelica::ElementPrefixes &prefixes,
                        bool isEach, const Element &element,
                        const ast::modelica::ConstrainingClause *constraint) {
  return bridge->lowerComponent(clause, declaration, prefixes, isEach, element,
                                constraint);
}

mlir::LogicalResult Lowerer::lower(const ast::modelica::ExtendsClause &clause) {
  return bridge->lower(clause);
}

mlir::LogicalResult Lowerer::lower(const ast::modelica::ImportClause &clause) {
  return bridge->lower(clause);
}

mlir::LogicalResult
Lowerer::lower(const ast::modelica::ExternalClause &clause) {
  return bridge->lower(clause);
}

mlir::LogicalResult
Lowerer::lower(const ast::modelica::EquationSection &section) {
  return bridge->lower(section);
}

mlir::LogicalResult
Lowerer::lower(const ast::modelica::AlgorithmSection &section) {
  return bridge->lower(section);
}

mlir::LogicalResult Lowerer::lowerClassModification(
    const ast::modelica::ClassModification &modification,
    mlir::Region &region) {
  return bridge->lowerClassModification(modification, region);
}

mlir::LogicalResult
Lowerer::lowerModification(const ast::modelica::Modification &modification,
                           mlir::Region &region) {
  return bridge->lowerModification(modification, region);
}

mlir::LogicalResult Lowerer::lower(const ast::modelica::Argument &argument) {
  return bridge->lower(argument);
}

mlir::LogicalResult
Lowerer::lower(const ast::modelica::ElementModification &modification) {
  return bridge->lower(modification);
}

mlir::LogicalResult
Lowerer::lower(const ast::modelica::ElementRedeclaration &redeclaration) {
  return bridge->lower(redeclaration);
}

mlir::LogicalResult
Lowerer::lower(const ast::modelica::InheritanceModification &modification) {
  return bridge->lower(modification);
}

mlir::LogicalResult Lowerer::lower(const ast::modelica::Equation &equation) {
  return bridge->lower(equation);
}

mlir::LogicalResult
Lowerer::lower(const ast::modelica::EqualityEquation &equation) {
  return bridge->lower(equation);
}

mlir::LogicalResult
Lowerer::lower(const ast::modelica::CallEquation &equation) {
  return bridge->lower(equation);
}

mlir::LogicalResult
Lowerer::lower(const ast::modelica::ConnectEquation &equation) {
  return bridge->lower(equation);
}

mlir::LogicalResult Lowerer::lower(const ast::modelica::IfEquation &equation) {
  return bridge->lower(equation);
}

mlir::LogicalResult
Lowerer::lower(const ast::modelica::WhenEquation &equation) {
  return bridge->lower(equation);
}

mlir::LogicalResult Lowerer::lower(const ast::modelica::ForEquation &equation) {
  return bridge->lower(equation);
}

mlir::LogicalResult Lowerer::lower(const ast::modelica::Statement &statement) {
  return bridge->lower(statement);
}

mlir::LogicalResult
Lowerer::lower(const ast::modelica::AssignmentStatement &statement) {
  return bridge->lower(statement);
}

mlir::LogicalResult
Lowerer::lower(const ast::modelica::MultipleAssignmentStatement &statement) {
  return bridge->lower(statement);
}

mlir::LogicalResult
Lowerer::lower(const ast::modelica::CallStatement &statement) {
  return bridge->lower(statement);
}

mlir::LogicalResult
Lowerer::lower(const ast::modelica::BreakStatement &statement) {
  return bridge->lower(statement);
}

mlir::LogicalResult
Lowerer::lower(const ast::modelica::ReturnStatement &statement) {
  return bridge->lower(statement);
}

mlir::LogicalResult
Lowerer::lower(const ast::modelica::IfStatement &statement) {
  return bridge->lower(statement);
}

mlir::LogicalResult
Lowerer::lower(const ast::modelica::WhenStatement &statement) {
  return bridge->lower(statement);
}

mlir::LogicalResult
Lowerer::lower(const ast::modelica::ForStatement &statement) {
  return bridge->lower(statement);
}

mlir::LogicalResult
Lowerer::lower(const ast::modelica::WhileStatement &statement) {
  return bridge->lower(statement);
}

mlir::FailureOr<llvm::SmallVector<mlir::Value>>
Lowerer::lower(const ast::modelica::Expression &expression) {
  return bridge->lower(expression);
}

mlir::FailureOr<mlir::Value>
Lowerer::lower(const ast::modelica::IntegerLiteral &literal) {
  return bridge->lower(literal);
}

mlir::FailureOr<mlir::Value>
Lowerer::lower(const ast::modelica::RealLiteral &literal) {
  return bridge->lower(literal);
}

mlir::FailureOr<mlir::Value>
Lowerer::lower(const ast::modelica::StringLiteral &literal) {
  return bridge->lower(literal);
}

mlir::FailureOr<mlir::Value>
Lowerer::lower(const ast::modelica::BooleanLiteral &literal) {
  return bridge->lower(literal);
}

mlir::FailureOr<mlir::Value> Lowerer::lower(const ast::modelica::Time &time) {
  return bridge->lower(time);
}

mlir::FailureOr<mlir::Value> Lowerer::lower(const ast::modelica::End &end) {
  return bridge->lower(end);
}

mlir::FailureOr<mlir::Value>
Lowerer::lower(const ast::modelica::ComponentReference &reference) {
  return bridge->lower(reference);
}

mlir::FailureOr<mlir::Value>
Lowerer::lower(const ast::modelica::UnaryOperation &operation) {
  return bridge->lower(operation);
}

mlir::FailureOr<mlir::Value>
Lowerer::lower(const ast::modelica::BinaryOperation &operation) {
  return bridge->lower(operation);
}

mlir::FailureOr<mlir::Value> Lowerer::lower(const ast::modelica::Range &range) {
  return bridge->lower(range);
}

mlir::FailureOr<mlir::Value>
Lowerer::lower(const ast::modelica::IfExpression &ifExpression) {
  return bridge->lower(ifExpression);
}

mlir::FailureOr<llvm::SmallVector<mlir::Value>>
Lowerer::lower(const ast::modelica::Call &call) {
  return bridge->lower(call);
}

mlir::FailureOr<std::optional<mlir::Value>> Lowerer::lowerOverloadedOperator(
    llvm::StringRef name, mlir::ValueRange operands, mlir::Location location) {
  return bridge->lowerOverloadedOperator(name, operands, location);
}

std::optional<mlir::FailureOr<llvm::SmallVector<mlir::Value>>>
Lowerer::lowerBuiltinCall(const ast::modelica::Call &call) {
  return bridge->lowerBuiltinCall(call);
}

mlir::FailureOr<mlir::Value>
Lowerer::lowerArrayFor(const ast::modelica::Call &call) {
  return bridge->lowerArrayFor(call);
}

mlir::FailureOr<mlir::Value>
Lowerer::lower(const ast::modelica::ArrayConstructor &constructor) {
  return bridge->lower(constructor);
}

mlir::FailureOr<mlir::Value>
Lowerer::lower(const ast::modelica::ArrayConcatenation &concatenation) {
  return bridge->lower(concatenation);
}

mlir::FailureOr<mlir::Value>
Lowerer::lower(const ast::modelica::Subscripted &subscripted) {
  return bridge->lower(subscripted);
}

mlir::FailureOr<mlir::Value> Lowerer::lowerSubscripts(
    mlir::Value array,
    ast::modelica::ChildrenRef<ast::modelica::Expression> subscripts,
    mlir::Location location, size_t leadingDims) {
  return bridge->lowerSubscripts(array, subscripts, location, leadingDims);
}

mlir::FailureOr<mlir::Value>
Lowerer::lower(const ast::modelica::MemberAccess &access) {
  return bridge->lower(access);
}

mlir::FailureOr<mlir::Value>
Lowerer::lowerMemberAccess(mlir::Value object, llvm::StringRef member,
                           mlir::Location location) {
  return bridge->lowerMemberAccess(object, member, location);
}

//===---------------------------------------------------------------------===//
// Utilities
//===---------------------------------------------------------------------===//

mlir::OpBuilder &Lowerer::builder() { return getContext().getBuilder(); }

ClassTree &Lowerer::getClassTree() { return getContext().getClassTree(); }

ClassNode *Lowerer::getScope() const { return bridge->getContext().getScope(); }

void Lowerer::setScope(ClassNode *scope) { getContext().setScope(scope); }

mlir::Location Lowerer::loc(const ast::ASTNode &node) {
  return loc(node.getLocation());
}

mlir::Location Lowerer::loc(const SourceRange &range) {
  return getContext().getLocation(range);
}

mlir::LogicalResult Lowerer::emitError(mlir::Location location,
                                       const llvm::Twine &message) {
  return getContext().emitError(location, message);
}

mlir::SymbolRefAttr Lowerer::getSymbolRef(const Name &name) {
  llvm::SmallVector<mlir::FlatSymbolRefAttr> nested;
  llvm::StringRef rootName = name.global ? "." : llvm::StringRef(name.parts[0]);

  for (size_t i = name.global ? 0 : 1; i < name.parts.size(); ++i) {
    nested.push_back(
        mlir::FlatSymbolRefAttr::get(builder().getContext(), name.parts[i]));
  }

  return mlir::SymbolRefAttr::get(builder().getContext(), rootName, nested);
}

mlir::SymbolRefAttr Lowerer::getAbsoluteSymbolRef(ClassNode *classNode) {
  llvm::SmallVector<llvm::StringRef> path = classNode->getPath();
  llvm::SmallVector<mlir::FlatSymbolRefAttr> nested;

  for (llvm::StringRef part : llvm::drop_begin(path)) {
    nested.push_back(
        mlir::FlatSymbolRefAttr::get(builder().getContext(), part));
  }

  return mlir::SymbolRefAttr::get(builder().getContext(), path.front(), nested);
}

void Lowerer::pushIterator(llvm::StringRef name, mlir::Value value) {
  getContext().pushIterator(name, value);
}

void Lowerer::popIterator() { getContext().popIterator(); }

mlir::Value Lowerer::lookupIterator(llvm::StringRef name) const {
  return bridge->getContext().lookupIterator(name);
}

std::string Lowerer::getSuggestion(llvm::StringRef name,
                                   llvm::ArrayRef<std::string> candidates) {
  // Names differing in more than about a third of their characters are
  // considered unrelated.
  unsigned maxDistance = (name.size() + 2) / 3;
  llvm::StringRef closest;
  unsigned minDistance = maxDistance + 1;

  for (llvm::StringRef candidate : candidates) {
    unsigned distance = name.edit_distance(candidate, true, maxDistance);

    // Abbreviations, as 'Bool' for 'Boolean', are close regardless of the
    // number of missing characters.
    if (name.size() >= 3 && candidate.starts_with(name)) {
      distance = 1;
    }

    // Names sharing no characters, as two different one-letter names, are
    // unrelated.
    if (distance != 0 && distance < name.size() && distance < minDistance) {
      minDistance = distance;
      closest = candidate;
    }
  }

  if (closest.empty()) {
    return "";
  }

  return "; did you mean '" + closest.str() + "'?";
}

std::string Lowerer::getNameSuggestion(llvm::StringRef name, bool isValue) {
  llvm::SmallVector<std::string> candidates;

  if (!isValue) {
    getClassTree().collectVisibleClassNames(getScope(), candidates);
    return getSuggestion(name, candidates);
  }

  // The names of values are most likely misspelled iterators or components.
  for (llvm::StringRef iterator : bridge->getContext().getIteratorNames()) {
    candidates.push_back(iterator.str());
  }

  // The lookup stops at the encapsulated classes.
  for (ClassNode *node = getScope(); node; node = node->getParent()) {
    llvm::SmallVector<Element> components;
    getClassTree().collectComponents(node, components);

    for (const Element &component : components) {
      candidates.push_back(component.declaration->getName().str());
    }

    if (node->isEncapsulated()) {
      break;
    }
  }

  return getSuggestion(name, candidates);
}

llvm::Expected<ClassNode *> Lowerer::getDerivedFunction(ClassNode *classNode) {
  llvm::SmallPtrSet<ClassNode *, 4> visited{classNode};
  ClassNode *current = classNode;

  while (current->getDefinition() && current->getDefinition()->getForm() ==
                                         ClassDefinition::Form::Derivative) {
    const Name &derivedName = current->getDefinition()->getDerivedFunction();
    auto derived = getClassTree().lookup(current->getParent(), derivedName);

    if (!derived || !derived->isClass()) {
      return llvm::createStringError("can't find the function '" +
                                     derivedName.toString() + "' derived by '" +
                                     current->getName().str() + "'");
    }

    current = derived->classNode;

    if (!visited.insert(current).second) {
      return llvm::createStringError("the derivative definition of '" +
                                     classNode->getName().str() +
                                     "' is cyclic");
    }
  }

  return current;
}

ClassNode *Lowerer::followAliases(ClassNode *classNode) {
  llvm::SmallPtrSet<ClassNode *, 4> visited;

  while (classNode && classNode->getDefinition() &&
         classNode->getDefinition()->getForm() ==
             ClassDefinition::Form::Short &&
         visited.insert(classNode).second) {
    classNode = getClassTree().getShortClassBase(classNode);
  }

  return classNode;
}

/// Convert the value of an annotation into an attribute. Expressions that
/// can't be represented by builtin attributes are converted to unit
/// attributes.
mlir::Attribute Lowerer::getAnnotationValue(const Expression &expression) {

  if (auto literal = expression.dyn_cast<IntegerLiteral>()) {
    return builder().getI64IntegerAttr(literal->getValue());
  }

  if (auto literal = expression.dyn_cast<RealLiteral>()) {
    return builder().getF64FloatAttr(literal->getValue());
  }

  if (auto literal = expression.dyn_cast<StringLiteral>()) {
    return builder().getStringAttr(literal->getValue());
  }

  if (auto literal = expression.dyn_cast<BooleanLiteral>()) {
    return builder().getBoolAttr(literal->getValue());
  }

  if (auto operation = expression.dyn_cast<UnaryOperation>();
      operation && operation->getOperator() == UnaryOperator::Minus) {
    if (auto literal = operation->getOperand()->dyn_cast<IntegerLiteral>()) {
      return builder().getI64IntegerAttr(-literal->getValue());
    }

    if (auto literal = operation->getOperand()->dyn_cast<RealLiteral>()) {
      return builder().getF64FloatAttr(-literal->getValue());
    }
  }

  if (auto constructor = expression.dyn_cast<ArrayConstructor>();
      constructor && constructor->getIterators().empty()) {
    llvm::SmallVector<mlir::Attribute> elements;

    for (const Child<Expression> &element : constructor->getElements()) {
      elements.push_back(getAnnotationValue(*element));
    }

    return builder().getArrayAttr(elements);
  }

  if (auto reference = expression.dyn_cast<ComponentReference>()) {
    return getSymbolRef(reference->getName());
  }

  if (auto call = expression.dyn_cast<Call>()) {
    mlir::NamedAttrList attrs;
    attrs.append("$call", getSymbolRef(call->getCallee()->getName()));

    llvm::SmallVector<mlir::Attribute> args;

    for (const Child<Expression> &arg : call->getArguments()) {
      args.push_back(getAnnotationValue(*arg));
    }

    if (!args.empty()) {
      attrs.append("$args", builder().getArrayAttr(args));
    }

    for (const Child<NamedArgument> &arg : call->getNamedArguments()) {
      if (!attrs.get(arg->getName())) {
        attrs.append(arg->getName(), getAnnotationValue(*arg->getValue()));
      }
    }

    return attrs.getDictionary(builder().getContext());
  }

  return builder().getUnitAttr();
}

mlir::DictionaryAttr
Lowerer::getAnnotation(const ClassModification *annotation) {
  if (!annotation) {
    return nullptr;
  }

  mlir::NamedAttrList attrs;

  for (const Child<Argument> &argument : annotation->getArguments()) {
    auto modification = argument->dyn_cast<ElementModification>();

    if (!modification) {
      continue;
    }

    std::string name = modification->getName().toString();

    if (attrs.get(name)) {
      continue;
    }

    const Modification *value = modification->getModification();

    if (!value) {
      attrs.append(name, builder().getUnitAttr());
      continue;
    }

    mlir::DictionaryAttr nested = getAnnotation(value->getClassModification());

    if (!value->getValue()) {
      attrs.append(name, nested ? mlir::Attribute(nested)
                                : mlir::Attribute(builder().getUnitAttr()));
      continue;
    }

    mlir::Attribute converted = getAnnotationValue(*value->getValue());

    if (nested) {
      mlir::NamedAttrList merged(nested);
      merged.append("$value", converted);
      attrs.append(name, merged.getDictionary(builder().getContext()));
    } else {
      attrs.append(name, converted);
    }
  }

  return attrs.getDictionary(builder().getContext());
}

//===---------------------------------------------------------------------===//
// Expressions
//===---------------------------------------------------------------------===//

mlir::FailureOr<mlir::Value>
Lowerer::lowerExpression(const Expression &expression) {
  auto results = lower(expression);

  if (mlir::failed(results)) {
    return mlir::failure();
  }

  if (results->empty()) {
    return emitError(loc(expression), "the expression has no value");
  }

  // The first output of functions with multiple outputs is used.
  return (*results)[0];
}

mlir::LogicalResult
Lowerer::lowerDimensions(llvm::ArrayRef<const Expression *> subscripts,
                         llvm::SmallVectorImpl<mlir::Attribute> &dimensions,
                         mlir::Region &region, mlir::Location location) {
  mlir::MLIRContext *context = builder().getContext();
  llvm::SmallVector<const Expression *> expressions;

  for (const Expression *subscript : subscripts) {
    if (subscript->isa<Colon>()) {
      dimensions.push_back(DimensionAttr::get(context, DimensionKind::colon));
      continue;
    }

    if (auto literal = subscript->dyn_cast<IntegerLiteral>()) {
      dimensions.push_back(DimensionAttr::get(context, literal->getValue()));
      continue;
    }

    // Dimensions indexed by Boolean or enumeration types.
    if (auto reference = subscript->dyn_cast<ComponentReference>()) {
      if (auto element =
              getClassTree().lookup(getScope(), reference->getName());
          element && element->isClass()) {
        ClassNode *classNode = element->classNode;

        if (classNode->getPredefined() == PredefinedClass::Boolean) {
          dimensions.push_back(
              DimensionAttr::get(context, DimensionKind::boolean));
          continue;
        }

        dimensions.push_back(
            DimensionAttr::get(context, getSymbolRef(reference->getName())));
        continue;
      }
    }

    dimensions.push_back(
        DimensionAttr::get(context, DimensionKind::expression));
    expressions.push_back(subscript);
  }

  if (expressions.empty()) {
    return mlir::success();
  }

  {
    mlir::OpBuilder::InsertionGuard guard(builder());
    builder().setInsertionPointToStart(&region.emplaceBlock());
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

  return mlir::success();
}

mlir::FailureOr<mlir::Value>
Lowerer::toZeroBasedIndex(mlir::Value index, mlir::Location location) {
  if (!mlir::isa<IntegerType>(mlir::getElementTypeOrSelf(index.getType()))) {
    return index;
  }

  mlir::MLIRContext *context = builder().getContext();

  auto eraseIfUnused = [](mlir::Value value) {
    if (mlir::Operation *op = value.getDefiningOp(); op && op->use_empty()) {
      op->erase();
    }
  };

  // Literal indices are shifted directly.
  if (auto constantOp = index.getDefiningOp<ConstantOp>()) {
    if (auto integerAttr =
            mlir::dyn_cast<mlir::modelica::IntegerAttr>(constantOp.getValue());
        integerAttr && !integerAttr.getUnit()) {
      mlir::Value result =
          builder()
              .create<ConstantOp>(location,
                                  mlir::modelica::IntegerAttr::get(
                                      context, integerAttr.getValue() - 1))
              .getResult();

      eraseIfUnused(index);
      return result;
    }
  }

  // Ranges are kept as such, so that they can be recognized as slices.
  if (auto rangeOp = index.getDefiningOp<RangeOp>()) {
    mlir::Value start = rangeOp.getStart();
    mlir::Value stop = rangeOp.getStop();
    auto newStart = toZeroBasedIndex(start, location);
    auto newStop = toZeroBasedIndex(stop, location);

    if (mlir::failed(newStart) || mlir::failed(newStop)) {
      return mlir::failure();
    }

    llvm::SmallVector<mlir::Value, 3> operands{*newStart, *newStop};

    if (mlir::Value step = rangeOp.getStep()) {
      operands.push_back(step);
    }

    auto result = createInferred<RangeOp>(location, operands);

    if (mlir::failed(result)) {
      return mlir::failure();
    }

    eraseIfUnused(index);
    eraseIfUnused(start);
    eraseIfUnused(stop);
    return result;
  }

  // The elements of vector constructors are shifted one by one, so that
  // literal elements remain constants.
  if (auto arrayOp = index.getDefiningOp<ArrayOp>();
      arrayOp && llvm::none_of(arrayOp.getValues(), [](mlir::Value element) {
        return mlir::isa<mlir::RankedTensorType>(element.getType());
      })) {
    llvm::SmallVector<mlir::Value> elements(arrayOp.getValues());
    llvm::SmallVector<mlir::Value> newElements;

    for (mlir::Value element : elements) {
      auto newElement = toZeroBasedIndex(element, location);

      if (mlir::failed(newElement)) {
        return mlir::failure();
      }

      newElements.push_back(*newElement);
    }

    auto result = createInferred<ArrayOp>(location, newElements);

    if (mlir::failed(result)) {
      return mlir::failure();
    }

    eraseIfUnused(index);

    for (mlir::Value element : elements) {
      eraseIfUnused(element);
    }

    return result;
  }

  mlir::Value one =
      builder()
          .create<ConstantOp>(location,
                              mlir::modelica::IntegerAttr::get(context, 1))
          .getResult();

  if (mlir::isa<mlir::RankedTensorType>(index.getType())) {
    return createInferred<SubEWOp>(location, {index, one});
  }

  return createInferred<SubOp>(location, {index, one});
}

mlir::FailureOr<llvm::SmallVector<const Expression *>>
Lowerer::getBuiltinArguments(const Call &call,
                             llvm::ArrayRef<llvm::StringRef> parameters,
                             size_t minArguments) {
  mlir::Location location = loc(call);
  llvm::SmallVector<const Expression *> arguments(parameters.size(), nullptr);

  if (call.getArguments().size() > parameters.size()) {
    return emitError(location, "too many arguments");
  }

  for (auto [index, argument] : llvm::enumerate(call.getArguments())) {
    arguments[index] = argument.get();
  }

  for (const Child<NamedArgument> &argument : call.getNamedArguments()) {
    auto it = llvm::find(parameters, argument->getName());

    if (it == parameters.end()) {
      return emitError(location,
                       "unknown argument '" + argument->getName() + "'");
    }

    arguments[std::distance(parameters.begin(), it)] = argument->getValue();
  }

  // Drop the trailing omitted arguments.
  while (!arguments.empty() && !arguments.back()) {
    arguments.pop_back();
  }

  // Optional arguments may be omitted, while the mandatory ones are
  // required. Omitted arguments are null.
  if (arguments.size() < minArguments ||
      llvm::is_contained(llvm::ArrayRef(arguments).take_front(minArguments),
                         nullptr)) {
    return emitError(location, "missing arguments");
  }

  return arguments;
}

//===---------------------------------------------------------------------===//
// Equations and statements
//===---------------------------------------------------------------------===//

mlir::LogicalResult Lowerer::lowerEquations(ChildrenRef<Equation> equations) {
  for (const Child<Equation> &equation : equations) {
    if (mlir::failed(lower(*equation))) {
      return mlir::failure();
    }
  }

  return mlir::success();
}

mlir::LogicalResult
Lowerer::lowerStatements(ChildrenRef<Statement> statements) {
  for (const Child<Statement> &statement : statements) {
    if (mlir::failed(lower(*statement))) {
      return mlir::failure();
    }
  }

  return mlir::success();
}
} // namespace marco::import::modelica
