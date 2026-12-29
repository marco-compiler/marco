#ifndef MARCO_IMPORT_MODELICA_CLASSTREE_H
#define MARCO_IMPORT_MODELICA_CLASSTREE_H

#include "marco/AST/Modelica/AST.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/StringMap.h"
#include "llvm/ADT/StringSet.h"
#include <functional>
#include <memory>
#include <optional>
#include <vector>

namespace marco::import::modelica {
/// Classes predefined by the language.
enum class PredefinedClass {
  None,
  Real,
  Integer,
  Boolean,
  String,
  StateSelect,
  AssertionLevel,
  ExternalObject,
  Connections,
  Clock
};

/// How much of a class of a library is needed by the classes of the user.
enum class ClassUsage {
  /// The class is not needed.
  None,

  /// Only some elements of the package are needed.
  Partial,

  /// The whole class is needed.
  Whole
};

class ClassNode;

/// Element found by a lookup: either a class or a component.
struct Element {
  enum class Kind { Class, Component };

  Kind kind = Kind::Class;

  /// The class, for elements of kind 'Class'.
  ClassNode *classNode = nullptr;

  /// The declaration, for elements of kind 'Component'.
  const ast::modelica::ComponentClause *clause = nullptr;
  const ast::modelica::ComponentDeclaration *declaration = nullptr;

  /// The class declaring the element.
  ClassNode *owner = nullptr;

  /// For inherited elements, the class whose lookup found the element. The
  /// names used by the declaration are resolved in this class first, so that
  /// the redeclarations of the derived class take effect.
  ClassNode *accessScope = nullptr;

  bool isClass() const { return kind == Kind::Class; }
  bool isComponent() const { return kind == Kind::Component; }
};

/// Node of the class tree. Each node corresponds to a
/// class definition, a predefined class, or the unnamed root.
class ClassNode {
public:
  ClassNode(std::string name, ClassNode *parent,
            const ast::modelica::ClassDefinition *definition,
            PredefinedClass predefined = PredefinedClass::None);

  llvm::StringRef getName() const { return name; }
  ClassNode *getParent() const { return parent; }
  bool isRoot() const { return parent == nullptr; }

  const ast::modelica::ClassDefinition *getDefinition() const {
    return definition;
  }

  PredefinedClass getPredefined() const { return predefined; }
  bool isPredefined() const { return predefined != PredefinedClass::None; }

  /// Whether the class has been loaded from a library, rather than being
  /// defined in the files given by the user.
  bool isLibrary() const { return library; }

  /// Get how much of the class is needed. The classes of the user are always
  /// needed.
  ClassUsage getUsage() const { return library ? usage : ClassUsage::Whole; }

  void setUsage(ClassUsage newUsage) { usage = newUsage; }

  /// Get the names from the root to this class.
  llvm::SmallVector<llvm::StringRef> getPath() const;

  /// Get the path as a dotted string, for diagnostics.
  std::string getPathString() const;

  bool isEnumeration() const;
  bool isEncapsulated() const;

  /// Get the literals of enumerations.
  llvm::ArrayRef<std::string> getEnumerationLiterals() const {
    return literals;
  }

  llvm::ArrayRef<std::unique_ptr<ClassNode>> getChildren() const {
    return children;
  }

  ClassNode *getChild(llvm::StringRef childName) const;

  ClassNode *addChild(std::unique_ptr<ClassNode> child);

  /// Local components, extends-clauses and import-clauses.
  const llvm::StringMap<Element> &getComponents() const { return components; }

  llvm::ArrayRef<const ast::modelica::ExtendsClause *>
  getExtendsClauses() const {
    return extendsClauses;
  }

  llvm::ArrayRef<const ast::modelica::ImportClause *> getImports() const {
    return imports;
  }

  /// Populate the node from its definition, creating the nested classes.
  void populate();

private:
  std::string name;
  ClassNode *parent;
  const ast::modelica::ClassDefinition *definition;
  PredefinedClass predefined;

  std::vector<std::unique_ptr<ClassNode>> children;
  llvm::StringMap<ClassNode *> childrenByName;
  llvm::StringMap<Element> components;
  std::vector<const ast::modelica::ExtendsClause *> extendsClauses;
  std::vector<const ast::modelica::ImportClause *> imports;
  std::vector<std::string> literals;

  bool library = false;
  ClassUsage usage = ClassUsage::None;

  /// The files defining the nested classes that have not been loaded yet, by
  /// class name.
  llvm::StringMap<std::string> unloadedFiles;

  friend class ClassTree;
};

/// Get the pointers to the given nodes. They remain valid also if other nodes
/// are added by the lookups, which load the files of the libraries.
llvm::SmallVector<ClassNode *>
getNodes(llvm::ArrayRef<std::unique_ptr<ClassNode>> nodes);

/// Class tree built from the parsed files, implementing the lookup of names.
/// Replaceable classes are resolved to their constraining
/// classes, falling back to the declared ones for the
/// elements outside the constraining interface. Replaceable components are
/// resolved to their declared classes.
class ClassTree {
public:
  /// Function parsing a file of a library. The AST must outlive the tree. A
  /// null pointer is returned if the file can't be parsed.
  using LibraryLoader =
      std::function<const ast::modelica::StoredDefinition *(llvm::StringRef)>;

  /// Issue about the libraries, to be reported to the user.
  struct LibraryIssue {
    std::string message;
    SourceRange location;
  };

  ClassTree();

  /// Set the ordered list of directories containing the libraries, whose files
  /// are loaded when the lookup reaches the classes they define.
  void setLibraries(std::vector<std::string> paths, LibraryLoader loader);

  ClassNode *getRoot() { return root.get(); }

  /// Add the classes of a file. Classes of files with a within-clause are
  /// placed within the given package, which must have already been added.
  /// Returns the package that could not be found, if any.
  std::optional<std::string> add(const ast::modelica::StoredDefinition &file);

  /// Get the outermost classes of the files that have been added, which
  /// excludes the ones loaded from the libraries.
  llvm::ArrayRef<ClassNode *> getUserClasses() const { return userClasses; }

  /// Get the classes of the files that have not been added, as the package
  /// containing them already has a class with the same name.
  llvm::ArrayRef<const ast::modelica::ClassDefinition *>
  getDuplicateClasses() const {
    return duplicateClasses;
  }

  /// Get a class nested into another one, loading it if it belongs to a
  /// library.
  ClassNode *getChild(ClassNode *classNode, llvm::StringRef name);

  /// Load all the classes directly nested into a class of a library.
  void loadChildren(ClassNode *classNode);

  /// Mark a component clause of a package of a library as needed. Returns
  /// whether it was not already marked.
  bool addUsedClause(const ast::modelica::ComponentClause *clause) {
    return usedClauses.insert(clause).second;
  }

  /// Get whether a component clause is needed, given the class declaring it.
  bool isUsed(const ast::modelica::ComponentClause *clause,
              const ClassNode *owner) const {
    return owner->getUsage() != ClassUsage::Partial ||
           usedClauses.contains(clause);
  }

  /// Get whether the parsing of any file of the libraries has failed.
  bool hasLibraryErrors() const { return libraryErrors; }

  llvm::ArrayRef<LibraryIssue> getLibraryIssues() const {
    return libraryIssues;
  }

  /// Look up a simple name starting from the given scope.
  std::optional<Element> lookup(ClassNode *scope, llvm::StringRef name);

  /// Look up a name, possibly composite or global, starting from the given
  /// scope.
  std::optional<Element> lookup(ClassNode *scope,
                                const ast::modelica::Name &name);

  /// Look up an element of a class, including the inherited ones.
  std::optional<Element> lookupMember(ClassNode *classNode,
                                      llvm::StringRef name);

  /// Get the declared class of a component.
  ClassNode *getComponentClass(const Element &component);

  /// Get the base class of a short class definition, that is its
  /// constraining class if the class is replaceable.
  ClassNode *getShortClassBase(ClassNode *classNode);

  /// Get the base classes of a class.
  llvm::SmallVector<ClassNode *> getBaseClasses(ClassNode *classNode);

  /// Resolve a class by its absolute path.
  ClassNode *getClassByPath(llvm::ArrayRef<llvm::StringRef> path);

  /// Get the class an element refers to, following short class definitions
  /// of replaceable classes to their constraining classes.
  ClassNode *getElementClass(const Element &element);

  /// Get the class inherited by a class-extends redeclaration.
  ClassNode *getInheritedClass(ClassNode *classNode);

  /// Resolve the base class of an extends-clause of a class.
  ClassNode *resolveExtends(ClassNode *classNode,
                            const ast::modelica::ExtendsClause &clause);

  /// Get the names of the classes visible from a scope.
  void collectVisibleClassNames(ClassNode *scope,
                                llvm::SmallVectorImpl<std::string> &names);

  /// Get the components of a class in declaration order, including the
  /// inherited ones.
  void collectComponents(ClassNode *classNode,
                         llvm::SmallVectorImpl<Element> &components);

  /// Get the functions of an overloaded operator of an operator record, that
  /// is either an operator function or the functions of an operator.
  llvm::SmallVector<ClassNode *> getOperatorFunctions(ClassNode *record,
                                                      llvm::StringRef name);

private:
  std::optional<Element> lookupLocal(ClassNode *classNode, llvm::StringRef name,
                                     bool includeInherited);

  std::optional<Element> lookupInImports(ClassNode *classNode,
                                         llvm::StringRef name);

  ClassNode *resolveClass(ClassNode *scope, const ast::modelica::Name &name);

private:
  /// Get the node of a class redeclared within the modification of an
  /// extends-clause of the given class.
  ClassNode *
  getRedeclaredClass(const ast::modelica::ClassDefinition &definition,
                     ClassNode *classNode);

  /// Get the class of a library, looking for it in the directories.
  ClassNode *loadLibrary(llvm::StringRef name);

  /// Load a class of a library from its file, which is the 'package.mo' one
  /// for the classes stored as directories.
  ClassNode *loadClass(ClassNode *parent, llvm::StringRef name,
                       llvm::StringRef file);

  /// Collect the versions of the libraries required by a top-level class.
  void
  collectRequiredVersions(const ast::modelica::ClassDefinition &definition);

private:
  std::unique_ptr<ClassNode> root;

  std::vector<ClassNode *> userClasses;

  /// The directories containing the libraries.
  std::vector<std::string> libraryPaths;

  LibraryLoader libraryLoader;

  /// The versions of the libraries required by the classes, with the locations
  /// of the requirements.
  llvm::StringMap<std::pair<std::string, SourceRange>> requiredVersions;

  /// The names of the libraries already looked for.
  llvm::StringSet<> searchedLibraries;

  llvm::SmallVector<LibraryIssue> libraryIssues;
  bool libraryErrors = false;

  /// The needed component clauses of the packages of the libraries.
  llvm::DenseSet<const ast::modelica::ComponentClause *> usedClauses;

  /// The classes of the files clashing with the ones already added.
  std::vector<const ast::modelica::ClassDefinition *> duplicateClasses;

  /// Nodes of the classes redeclared within modifications.
  llvm::DenseMap<const ast::modelica::ClassDefinition *,
                 std::unique_ptr<ClassNode>>
      redeclaredClasses;

  /// Lookups in progress, used to detect cyclic definitions.
  llvm::DenseSet<std::pair<ClassNode *, const void *>> activeLookups;
};
} // namespace marco::import::modelica

#endif // MARCO_IMPORT_MODELICA_CLASSTREE_H
