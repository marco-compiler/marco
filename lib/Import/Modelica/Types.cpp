#include "marco/Import/Modelica/Lowerer.h"

using namespace ::marco;
using namespace ::marco::ast::modelica;
using namespace ::marco::import::modelica;
using namespace ::mlir::modelica;

namespace marco::import::modelica {
int64_t Lowerer::getStaticDimension(const Expression &subscript,
                                    ClassNode *scope) {
  if (auto literal = subscript.dyn_cast<IntegerLiteral>()) {
    return literal->getValue();
  }

  // Dimensions indexed by Boolean or enumeration types.
  if (auto reference = subscript.dyn_cast<ComponentReference>()) {
    if (auto element = getClassTree().lookup(scope, reference->getName());
        element && element->isClass()) {
      ClassNode *classNode = element->classNode;

      // Follow aliases of enumeration types.
      while (classNode && classNode->getDefinition() &&
             classNode->getDefinition()->getForm() ==
                 ClassDefinition::Form::Short) {
        classNode = getClassTree().getShortClassBase(classNode);
      }

      if (classNode && classNode->getPredefined() == PredefinedClass::Boolean) {
        return 2;
      }

      if (classNode && classNode->isEnumeration() &&
          !classNode->getEnumerationLiterals().empty()) {
        return classNode->getEnumerationLiterals().size();
      }
    }
  }

  return mlir::ShapedType::kDynamic;
}

mlir::FailureOr<mlir::Type> Lowerer::getClassType(ClassNode *classNode,
                                                  mlir::Location location) {
  if (!classNode) {
    return emitError(location, "unknown class");
  }

  if (mlir::Type cached =
          getContext().getTypeCache().lookupClassType(classNode)) {
    return cached;
  }

  if (!getContext().getTypeCache().beginClassType(classNode)) {
    return emitError(location, "cyclic definition of class '" +
                                   classNode->getPathString() + "'");
  }

  auto computeType = [&]() -> mlir::FailureOr<mlir::Type> {
    mlir::MLIRContext *context = builder().getContext();

    switch (classNode->getPredefined()) {
    case PredefinedClass::Real:
      return RealType::get(context);

    case PredefinedClass::Integer:
      return IntegerType::get(context);

    case PredefinedClass::Boolean:
      return BooleanType::get(context);

    case PredefinedClass::String:
      return StringType::get(context);

    case PredefinedClass::StateSelect:
    case PredefinedClass::AssertionLevel:
      return EnumerationType::get(context, getAbsoluteSymbolRef(classNode));

    case PredefinedClass::ExternalObject:
      return ObjectType::get(context, getAbsoluteSymbolRef(classNode));

    case PredefinedClass::Connections:
    case PredefinedClass::Clock:
      return emitError(location, "'" + classNode->getPathString() +
                                     "' can't be used as a type");

    case PredefinedClass::None:
      break;
    }

    const ClassDefinition *definition = classNode->getDefinition();

    switch (definition->getForm()) {
    case ClassDefinition::Form::Enumeration:
      return EnumerationType::get(context, getAbsoluteSymbolRef(classNode));

    case ClassDefinition::Form::Derivative:
      return emitError(location, "functions can't be used as types");

    case ClassDefinition::Form::Short: {
      auto baseType =
          getClassType(getClassTree().getShortClassBase(classNode), location);

      if (mlir::failed(baseType)) {
        return mlir::failure();
      }

      // The dimensions of the short class definition precede the ones of
      // the base class.
      llvm::SmallVector<int64_t> shape;

      for (const Child<Expression> &subscript : definition->getSubscripts()) {
        shape.push_back(getStaticDimension(*subscript, classNode->getParent()));
      }

      llvm::append_range(shape, getShape(*baseType));
      return getValueType(shape, mlir::getElementTypeOrSelf(*baseType));
    }

    case ClassDefinition::Form::Long:
    case ClassDefinition::Form::ClassExtends:
      break;
    }

    if (definition->getRestriction() == ClassRestriction::Function ||
        definition->getRestriction() == ClassRestriction::OperatorFunction) {
      return emitError(location, "functions can't be used as types");
    }

    // Classes extending a simple type without declaring components, such as
    // 'type T extends Real; end T;', have the values of the base type.
    llvm::SmallVector<ClassNode *> baseClasses =
        getClassTree().getBaseClasses(classNode);

    if (classNode->getComponents().empty() && baseClasses.size() == 1) {
      auto baseType = getClassType(baseClasses[0], location);

      if (mlir::succeeded(baseType) &&
          !mlir::isa<ObjectType>(mlir::getElementTypeOrSelf(*baseType))) {
        return baseType;
      }
    }

    return ObjectType::get(context, getAbsoluteSymbolRef(classNode));
  };

  auto type = computeType();
  getContext().getTypeCache().endClassType(classNode);

  if (mlir::failed(type)) {
    return mlir::failure();
  }

  getContext().getTypeCache().setClassType(classNode, *type);
  return *type;
}

mlir::FailureOr<mlir::Type>
Lowerer::getComponentType(const Element &component) {
  TypeCache &cache = getContext().getTypeCache();

  if (mlir::Type cached = cache.lookupComponentType(component.declaration,
                                                    component.accessScope)) {
    return cached;
  }

  // The errors have already been reported.
  if (cache.isComponentTypeFailed(component.declaration,
                                  component.accessScope)) {
    return mlir::failure();
  }

  auto type = computeComponentType(component);

  if (mlir::failed(type)) {
    cache.setComponentTypeFailed(component.declaration, component.accessScope);
    return mlir::failure();
  }

  cache.setComponentType(component.declaration, component.accessScope, *type);
  return *type;
}

mlir::FailureOr<mlir::Type>
Lowerer::computeComponentType(const Element &component) {

  mlir::Location location = loc(*component.declaration);
  ClassNode *classNode = getClassTree().getComponentClass(component);

  if (!classNode) {
    std::string typeName = component.clause->getTypeSpecifier().toString();

    return emitError(location, "unknown class '" + typeName + "'" +
                                   getNameSuggestion(typeName, false));
  }

  auto classType = getClassType(classNode, location);

  if (mlir::failed(classType)) {
    return mlir::failure();
  }

  // The dimensions of the declaration precede the ones of the type
  // specifier, which precede the ones of the class.
  llvm::SmallVector<int64_t> shape;

  for (const Child<Expression> &subscript :
       component.declaration->getSubscripts()) {
    shape.push_back(getStaticDimension(*subscript, component.owner));
  }

  for (const Child<Expression> &subscript : component.clause->getSubscripts()) {
    shape.push_back(getStaticDimension(*subscript, component.owner));
  }

  llvm::append_range(shape, getShape(*classType));

  return getValueType(shape, mlir::getElementTypeOrSelf(*classType));
}

ClassNode *Lowerer::getObjectClass(mlir::Type type) {
  auto objectType =
      mlir::dyn_cast<ObjectType>(mlir::getElementTypeOrSelf(type));

  if (!objectType) {
    return nullptr;
  }

  if (ClassNode *cached =
          getContext().getTypeCache().lookupObjectClass(objectType)) {
    return cached;
  }

  llvm::SmallVector<llvm::StringRef> path;
  mlir::SymbolRefAttr name = objectType.getClassName();
  path.push_back(name.getRootReference().getValue());

  for (mlir::FlatSymbolRefAttr nested : name.getNestedReferences()) {
    path.push_back(nested.getValue());
  }

  return getClassTree().getClassByPath(path);
}
} // namespace marco::import::modelica
