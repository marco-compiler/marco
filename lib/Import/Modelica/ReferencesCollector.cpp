#include "marco/Import/Modelica/ReferencesCollector.h"

using namespace ::marco;
using namespace ::marco::ast::modelica;
using namespace ::marco::import::modelica;

namespace {
/// Get the annotation of a node, if any. It doesn't affect the behavior of the
/// model, apart from the functions.
const Node *getAnnotation(const Node &node) {
  if (auto definition = node.dyn_cast<ClassDefinition>()) {
    return definition->getDescription().annotation.get();
  }

  if (auto declaration = node.dyn_cast<ComponentDeclaration>()) {
    return declaration->getDescription().annotation.get();
  }

  if (auto equation = node.dyn_cast<Equation>()) {
    return equation->getDescription().annotation.get();
  }

  if (auto statement = node.dyn_cast<Statement>()) {
    return statement->getDescription().annotation.get();
  }

  if (auto extendsClause = node.dyn_cast<ExtendsClause>()) {
    return extendsClause->getAnnotation();
  }

  if (auto externalClause = node.dyn_cast<ExternalClause>()) {
    return externalClause->getAnnotation();
  }

  if (auto constrainingClause = node.dyn_cast<ConstrainingClause>()) {
    return constrainingClause->getAnnotation();
  }

  return nullptr;
}

/// Get whether the elements of a class can be considered separately.
bool isPackage(const ClassNode *classNode) {
  return classNode->getDefinition()->getRestriction() ==
         ClassRestriction::Package;
}
} // namespace

namespace marco::import::modelica {
ReferencesCollector::ReferencesCollector(ClassTree &classTree)
    : classTree(classTree) {}

void ReferencesCollector::collect(ClassNode *classNode) {
  use(classNode, ClassUsage::Whole);
  run();
}

void ReferencesCollector::collect(const Name &name) {
  useName(classTree.getRoot(), name);
  run();
}

void ReferencesCollector::run() {
  while (!pending.empty()) {
    std::function<void()> visitFn = std::move(pending.back());
    pending.pop_back();
    visitFn();
  }
}

void ReferencesCollector::use(ClassNode *classNode, ClassUsage usage) {
  if (!classNode || !classNode->getDefinition()) {
    return;
  }

  if (!isPackage(classNode)) {
    usage = ClassUsage::Whole;
  }

  if (classNode->getUsage() < usage) {
    classNode->setUsage(usage);
  }

  if (visitedInheritance.insert(classNode).second) {
    use(classNode->getParent(), ClassUsage::Partial);
    pending.push_back([this, classNode]() { visitInheritance(classNode); });
  }

  if (usage == ClassUsage::Whole && visitedWhole.insert(classNode).second) {
    pending.push_back([this, classNode]() { visitWhole(classNode); });
  }
}

void ReferencesCollector::useName(ClassNode *scope, const Name &name) {
  if (!scope || name.parts.empty()) {
    return;
  }

  std::optional<Element> element;

  for (size_t i = 0, e = name.parts.size(); i < e; ++i) {
    if (i == 0) {
      Name first;
      first.global = name.global;
      first.parts.push_back(name.parts[0]);
      element = classTree.lookup(scope, first);
    } else {
      element = classTree.lookupMember(classTree.getElementClass(*element),
                                       name.parts[i]);
    }

    if (!element) {
      // The error is reported by the lowering.
      return;
    }

    useElement(*element, i + 1 == e ? ClassUsage::Whole : ClassUsage::Partial);
  }
}

void ReferencesCollector::useElement(const Element &element, ClassUsage usage) {
  if (element.isClass()) {
    use(element.classNode, usage);
    return;
  }

  ClassNode *owner = element.owner;
  use(owner, ClassUsage::Partial);

  if (owner->getUsage() == ClassUsage::Partial &&
      classTree.addUsedClause(element.clause)) {
    pending.push_back(
        [this, clause = element.clause, owner]() { visit(*clause, owner); });
  }
}

void ReferencesCollector::visitInheritance(ClassNode *classNode) {
  const ClassDefinition &definition = *classNode->getDefinition();

  // The names of the short and derivative definitions are resolved in the
  // enclosing class.
  ClassNode *parent = classNode->getParent();

  switch (definition.getForm()) {
  case ClassDefinition::Form::Short:
    useName(parent, definition.getBaseClass());

    if (const ClassModification *modification =
            definition.getClassModification()) {
      visit(*modification, parent);
    }

    break;

  case ClassDefinition::Form::Derivative:
    useName(parent, definition.getDerivedFunction());
    break;

  case ClassDefinition::Form::ClassExtends:
    use(classTree.getInheritedClass(classNode), ClassUsage::Whole);
    break;

  case ClassDefinition::Form::Long:
  case ClassDefinition::Form::Enumeration:
    break;
  }

  if (const ConstrainingClause *clause = definition.getConstrainingClause()) {
    visit(*clause, parent);
  }

  for (const ExtendsClause *clause : classNode->getExtendsClauses()) {
    use(classTree.resolveExtends(classNode, *clause), ClassUsage::Whole);
    visit(*clause, classNode);
  }
}

void ReferencesCollector::visitWhole(ClassNode *classNode) {
  const ClassDefinition &definition = *classNode->getDefinition();
  classTree.loadChildren(classNode);

  for (ClassNode *child : getNodes(classNode->getChildren())) {
    use(child, ClassUsage::Whole);
  }

  visitChildren(definition, classNode);

  if (definition.getRestriction() == ClassRestriction::Function ||
      definition.getRestriction() == ClassRestriction::OperatorFunction) {
    visitFunctionAnnotation(definition, classNode);
  }
}

void ReferencesCollector::visit(const Node &node, ClassNode *scope) {
  if (auto definition = node.dyn_cast<ClassDefinition>()) {
    // The nested classes have their own nodes. This is instead a class
    // redeclared within a modification, whose names are resolved in the scope
    // of the modification.
    if (scope->getChild(definition->getName()) &&
        scope->getChild(definition->getName())->getDefinition() == definition) {
      return;
    }

    useName(scope, definition->getBaseClass());
  } else if (auto clause = node.dyn_cast<ComponentClause>()) {
    useName(scope, clause->getTypeSpecifier());
  } else if (auto extendsClause = node.dyn_cast<ExtendsClause>()) {
    useName(scope, extendsClause->getBaseClass());
  } else if (auto constrainingClause = node.dyn_cast<ConstrainingClause>()) {
    useName(scope, constrainingClause->getTypeSpecifier());
  } else if (auto reference = node.dyn_cast<ComponentReference>()) {
    useName(scope, reference->getName());
  } else if (auto application = node.dyn_cast<FunctionPartialApplication>()) {
    useName(scope, application->getFunction());
  }

  visitChildren(node, scope);
}

void ReferencesCollector::visitChildren(const Node &node, ClassNode *scope) {
  const Node *annotation = getAnnotation(node);

  // The walk doesn't modify the node.
  const_cast<Node &>(node).walkChildren([&](Node *child) {
    if (child != annotation) {
      visit(*child, scope);
    }
  });
}

void ReferencesCollector::visitFunctionAnnotation(
    const ClassDefinition &function, ClassNode *scope) {
  const ClassModification *annotation =
      function.getDescription().annotation.get();

  if (!annotation) {
    return;
  }

  for (const Child<Argument> &argument : annotation->getArguments()) {
    auto element = argument->dyn_cast<ElementModification>();

    if (element && (element->getName().toString() == "derivative" ||
                    element->getName().toString() == "inverse")) {
      visit(*element, scope);
    }
  }
}
} // namespace marco::import::modelica
