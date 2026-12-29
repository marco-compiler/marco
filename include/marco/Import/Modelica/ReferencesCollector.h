#ifndef MARCO_IMPORT_MODELICA_REFERENCESCOLLECTOR_H
#define MARCO_IMPORT_MODELICA_REFERENCESCOLLECTOR_H

#include "marco/Import/Modelica/ClassTree.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/SmallVector.h"
#include <functional>

namespace marco::import::modelica {
/// Determine which classes of the libraries are needed, starting from the ones
/// of the user and following the names they refer to. The files of the
/// libraries are loaded while looking up the names.
/// Only the referred elements of the packages are considered, while the other
/// classes are taken as a whole. The names whose meaning depends on the
/// instantiation (e.g. because of redeclarations) may lead to more classes
/// than the needed ones.
class ReferencesCollector {
public:
  explicit ReferencesCollector(ClassTree &classTree);

  /// Mark a class as needed, together with the ones it refers to.
  void collect(ClassNode *classNode);

  /// Mark the class with the given name as needed, if it exists.
  void collect(const ast::modelica::Name &name);

private:
  /// Visit the classes and the components found so far.
  void run();

  /// Mark a class as needed.
  void use(ClassNode *classNode, ClassUsage usage);

  /// Mark the element a name refers to as needed.
  void useName(ClassNode *scope, const ast::modelica::Name &name);

  /// Mark an element as needed.
  void useElement(const Element &element, ClassUsage usage);

  /// Visit the elements of a class that are needed regardless of the usage,
  /// that is the inherited classes.
  void visitInheritance(ClassNode *classNode);

  /// Visit all the elements of a class.
  void visitWhole(ClassNode *classNode);

  /// Visit the names within a node, which are resolved in the given scope.
  void visit(const ast::modelica::Node &node, ClassNode *scope);

  void visitChildren(const ast::modelica::Node &node, ClassNode *scope);

  /// Visit the functions within the annotation of a function.
  void visitFunctionAnnotation(const ast::modelica::ClassDefinition &function,
                               ClassNode *scope);

private:
  ClassTree &classTree;

  /// The visits to be performed. They are not nested, as the chains of
  /// references may be long.
  llvm::SmallVector<std::function<void()>> pending;

  /// The classes already visited, for each kind of usage.
  llvm::DenseSet<ClassNode *> visitedInheritance;
  llvm::DenseSet<ClassNode *> visitedWhole;
};
} // namespace marco::import::modelica

#endif // MARCO_IMPORT_MODELICA_REFERENCESCOLLECTOR_H
