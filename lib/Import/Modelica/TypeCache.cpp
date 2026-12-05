#include "marco/Import/Modelica/TypeCache.h"
#include "marco/Dialect/Modelica/IR/Dialect.h"

using namespace ::marco;
using namespace ::marco::ast::modelica;
using namespace ::marco::import::modelica;
using namespace ::mlir::modelica;

namespace marco::import::modelica {
mlir::Type TypeCache::lookupClassType(ClassNode *classNode) const {
  return classTypes.lookup(classNode);
}

void TypeCache::setClassType(ClassNode *classNode, mlir::Type type) {
  classTypes[classNode] = type;

  if (auto objectType = mlir::dyn_cast<ObjectType>(type)) {
    objectClasses.try_emplace(objectType, classNode);
  }
}

bool TypeCache::beginClassType(ClassNode *classNode) {
  return classTypesInProgress.insert(classNode).second;
}

void TypeCache::endClassType(ClassNode *classNode) {
  classTypesInProgress.erase(classNode);
}

ClassNode *TypeCache::lookupObjectClass(mlir::Type objectType) const {
  return objectClasses.lookup(objectType);
}

mlir::Type TypeCache::lookupComponentType(const ComponentDeclaration *component,
                                          ClassNode *accessScope) const {
  return componentTypes.lookup({component, accessScope});
}

void TypeCache::setComponentType(const ComponentDeclaration *component,
                                 ClassNode *accessScope, mlir::Type type) {
  componentTypes[{component, accessScope}] = type;
}

bool TypeCache::isComponentTypeFailed(const ComponentDeclaration *component,
                                      ClassNode *accessScope) const {
  return failedComponentTypes.contains({component, accessScope});
}

void TypeCache::setComponentTypeFailed(const ComponentDeclaration *component,
                                       ClassNode *accessScope) {
  failedComponentTypes.insert({component, accessScope});
}
} // namespace marco::import::modelica
