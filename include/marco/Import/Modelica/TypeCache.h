#ifndef MARCO_IMPORT_MODELICA_TYPECACHE_H
#define MARCO_IMPORT_MODELICA_TYPECACHE_H

#include "marco/AST/Modelica/AST.h"
#include "marco/Import/Modelica/ClassTree.h"
#include "mlir/IR/Types.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"

namespace marco::import::modelica {
/// Types of the classes and of the components computed during the lowering,
/// which are reused as the class tree doesn't change. The classes whose type
/// is being computed are also tracked, in order to detect the cyclic
/// definitions.
class TypeCache {
public:
  /// Get the type of a class, if already computed.
  mlir::Type lookupClassType(ClassNode *classNode) const;

  /// Store the type of a class, and the class of the type if it's an object.
  void setClassType(ClassNode *classNode, mlir::Type type);

  /// Mark the type of a class as being computed. Returns false if it was
  /// already, that is if the definition of the class is cyclic.
  bool beginClassType(ClassNode *classNode);

  /// Mark the computation of the type of a class as ended, whether it
  /// succeeded or not. The computed type, if any, is stored separately.
  void endClassType(ClassNode *classNode);

  /// Get the class of an object type, if its type has been computed.
  ClassNode *lookupObjectClass(mlir::Type objectType) const;

  /// Get the type of a component accessed from the given scope, if already
  /// computed. The scope matters, as the redeclarations of the class
  /// accessing an inherited component may change its type.
  mlir::Type
  lookupComponentType(const ast::modelica::ComponentDeclaration *component,
                      ClassNode *accessScope) const;

  /// Store the type of a component accessed from the given scope.
  void setComponentType(const ast::modelica::ComponentDeclaration *component,
                        ClassNode *accessScope, mlir::Type type);

  /// Get whether the computation of the type of a component accessed from the
  /// given scope already failed, so that its errors are reported once.
  bool
  isComponentTypeFailed(const ast::modelica::ComponentDeclaration *component,
                        ClassNode *accessScope) const;

  /// Mark the computation of the type of a component accessed from the given
  /// scope as failed.
  void
  setComponentTypeFailed(const ast::modelica::ComponentDeclaration *component,
                         ClassNode *accessScope);

private:
  /// The computed types of the classes.
  llvm::DenseMap<ClassNode *, mlir::Type> classTypes;

  /// The classes of the computed object types, to go from a value of an
  /// object type back to its class.
  llvm::DenseMap<mlir::Type, ClassNode *> objectClasses;

  /// The classes whose type is being computed, on the chain of the
  /// computations depending on each other.
  llvm::DenseSet<ClassNode *> classTypesInProgress;

  /// The computed types of the components, by declaration and by the class
  /// through which the component has been accessed.
  llvm::DenseMap<
      std::pair<const ast::modelica::ComponentDeclaration *, ClassNode *>,
      mlir::Type>
      componentTypes;

  /// The components whose type couldn't be computed.
  llvm::DenseSet<
      std::pair<const ast::modelica::ComponentDeclaration *, ClassNode *>>
      failedComponentTypes;
};
} // namespace marco::import::modelica

#endif // MARCO_IMPORT_MODELICA_TYPECACHE_H
