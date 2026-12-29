#include "marco/Import/Modelica/ClassTree.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/Path.h"

using namespace ::marco;
using namespace ::marco::ast::modelica;
using namespace ::marco::import::modelica;

//===---------------------------------------------------------------------===//
// ClassNode
//===---------------------------------------------------------------------===//

namespace marco::import::modelica {
ClassNode::ClassNode(std::string name, ClassNode *parent,
                     const ClassDefinition *definition,
                     PredefinedClass predefined)
    : name(std::move(name)), parent(parent), definition(definition),
      predefined(predefined) {}

llvm::SmallVector<llvm::StringRef> ClassNode::getPath() const {
  llvm::SmallVector<llvm::StringRef> path;

  for (const ClassNode *node = this; node && !node->isRoot();
       node = node->parent) {
    path.push_back(node->name);
  }

  std::reverse(path.begin(), path.end());
  return path;
}

std::string ClassNode::getPathString() const {
  return llvm::join(getPath(), ".");
}

bool ClassNode::isEnumeration() const {
  if (predefined == PredefinedClass::StateSelect ||
      predefined == PredefinedClass::AssertionLevel) {
    return true;
  }

  return definition &&
         definition->getForm() == ClassDefinition::Form::Enumeration;
}

bool ClassNode::isEncapsulated() const {
  return definition && definition->isEncapsulated();
}

ClassNode *ClassNode::getChild(llvm::StringRef childName) const {
  auto it = childrenByName.find(childName);
  return it == childrenByName.end() ? nullptr : it->second;
}

ClassNode *ClassNode::addChild(std::unique_ptr<ClassNode> child) {
  if (childrenByName.contains(child->getName())) {
    return nullptr;
  }

  ClassNode *result = child.get();
  childrenByName[child->getName()] = result;
  children.push_back(std::move(child));
  return result;
}

llvm::SmallVector<ClassNode *>
getNodes(llvm::ArrayRef<std::unique_ptr<ClassNode>> nodes) {
  llvm::SmallVector<ClassNode *> result;

  for (const std::unique_ptr<ClassNode> &node : nodes) {
    result.push_back(node.get());
  }

  return result;
}

void ClassNode::populate() {
  if (!definition) {
    return;
  }

  for (const Child<EnumerationLiteral> &literal :
       definition->getEnumerationLiterals()) {
    literals.push_back(literal->getName().str());
  }

  for (const Child<Node> &element : definition->getElements()) {
    if (auto classDefinition = element->dyn_cast<ClassDefinition>()) {
      auto child = std::make_unique<ClassNode>(classDefinition->getName().str(),
                                               this, classDefinition);

      child->library = library;

      if (ClassNode *added = addChild(std::move(child))) {
        added->populate();
      }

      continue;
    }

    if (auto clause = element->dyn_cast<ComponentClause>()) {
      for (const Child<ComponentDeclaration> &declaration :
           clause->getDeclarations()) {
        Element component;
        component.kind = Element::Kind::Component;
        component.clause = clause;
        component.declaration = declaration.get();
        component.owner = this;
        components.try_emplace(declaration->getName(), component);
      }

      continue;
    }

    if (auto extendsClause = element->dyn_cast<ExtendsClause>()) {
      extendsClauses.push_back(extendsClause);
      continue;
    }

    if (auto importClause = element->dyn_cast<ImportClause>()) {
      imports.push_back(importClause);
    }
  }
}
} // namespace marco::import::modelica

//===---------------------------------------------------------------------===//
// ClassTree
//===---------------------------------------------------------------------===//

namespace {
/// Tags identifying the kinds of lookup in progress.
const char inheritedLookupTag = 0;
const char shortClassTag = 0;
const char inheritedClassTag = 0;

/// The file defining a class stored as a directory.
constexpr llvm::StringLiteral packageFileName = "package.mo";
constexpr llvm::StringLiteral fileExtension = ".mo";

/// File defining a library.
struct LibraryCandidate {
  std::string file;

  /// The version within the name of the file or of the directory, if any.
  std::string version;
};

/// Get the file defining the class corresponding to an entry of a directory,
/// together with the name of the entry without the extension. An empty path is
/// returned if the entry is not a class.
std::pair<std::string, std::string>
getClassFile(const llvm::sys::fs::directory_entry &entry) {
  llvm::StringRef path = entry.path();
  llvm::StringRef name = llvm::sys::path::filename(path);

  if (llvm::sys::fs::is_directory(path)) {
    llvm::SmallString<128> file(path);
    llvm::sys::path::append(file, packageFileName);

    if (llvm::sys::fs::exists(file)) {
      return {file.str().str(), name.str()};
    }
  } else if (name != packageFileName && name.consume_back(fileExtension)) {
    return {path.str(), name.str()};
  }

  return {};
}

/// Remove the build information from a version, which doesn't affect the
/// compatibility (e.g. '4.0.0+maint.om').
llvm::StringRef getVersionWithoutBuild(llvm::StringRef version) {
  return version.split('+').first;
}

/// Find the versions of a library within a directory. The one without a
/// version in its name comes first, followed by the other ones from the most
/// recent to the oldest.
void findLibraryCandidates(llvm::StringRef path, llvm::StringRef name,
                           std::vector<LibraryCandidate> &candidates) {
  std::vector<LibraryCandidate> result;
  std::error_code errorCode;

  for (llvm::sys::fs::directory_iterator it(path, errorCode), end;
       !errorCode && it != end; it.increment(errorCode)) {
    auto [file, entryName] = getClassFile(*it);
    llvm::StringRef version(entryName);

    if (!file.empty() && version.consume_front(name) &&
        (version.empty() || version.consume_front(" "))) {
      result.push_back({file, getVersionWithoutBuild(version).str()});
    }
  }

  llvm::sort(result, [](const auto &first, const auto &second) {
    if (first.version.empty() != second.version.empty()) {
      return first.version.empty();
    }

    int order = llvm::StringRef(first.version).compare_numeric(second.version);
    return order != 0 ? order > 0 : first.file < second.file;
  });

  candidates.insert(candidates.end(), result.begin(), result.end());
}

/// Find the files defining the classes nested into a class stored as a
/// directory.
void findNestedFiles(llvm::StringRef path,
                     llvm::StringMap<std::string> &files) {
  std::error_code errorCode;

  for (llvm::sys::fs::directory_iterator it(path, errorCode), end;
       !errorCode && it != end; it.increment(errorCode)) {
    auto [file, name] = getClassFile(*it);

    if (!file.empty()) {
      files.try_emplace(name, file);
    }
  }
}

/// Get the argument of a modification with the given name, if any.
const Argument *findArgument(const ClassModification *modification,
                             llvm::StringRef name) {
  if (!modification) {
    return nullptr;
  }

  for (const Child<Argument> &argument : modification->getArguments()) {
    if (auto element = argument->dyn_cast<ElementModification>();
        element && element->getName().toString() == name) {
      return argument.get();
    }
  }

  return nullptr;
}

/// Get the nested modification of an argument, if any.
const ClassModification *getClassModification(const Argument *argument) {
  auto element = argument ? argument->dyn_cast<ElementModification>() : nullptr;

  if (!element || !element->getModification()) {
    return nullptr;
  }

  return element->getModification()->getClassModification();
}

/// Get the value of a string argument, which is empty if it is not present.
std::string getStringArgument(const ClassModification *modification,
                              llvm::StringRef name) {
  const Argument *argument = findArgument(modification, name);
  auto element = argument ? argument->dyn_cast<ElementModification>() : nullptr;

  if (!element || !element->getModification() ||
      !element->getModification()->getValue()) {
    return "";
  }

  auto literal =
      element->getModification()->getValue()->dyn_cast<StringLiteral>();

  return literal ? literal->getValue().str() : "";
}

/// Get the version declared by a library, which is empty if unknown.
std::string getLibraryVersion(const ClassDefinition &definition) {
  return getVersionWithoutBuild(
             getStringArgument(definition.getDescription().annotation.get(),
                               "version"))
      .str();
}
} // namespace

namespace marco::import::modelica {
ClassTree::ClassTree()
    : root(std::make_unique<ClassNode>("", nullptr, nullptr)) {
  auto addPredefined = [&](llvm::StringRef name, PredefinedClass kind,
                           std::vector<std::string> literals = {}) {
    auto node =
        std::make_unique<ClassNode>(name.str(), root.get(), nullptr, kind);

    node->literals = std::move(literals);
    root->addChild(std::move(node));
  };

  // Predefined types.
  addPredefined("Real", PredefinedClass::Real);
  addPredefined("Integer", PredefinedClass::Integer);
  addPredefined("Boolean", PredefinedClass::Boolean);
  addPredefined("String", PredefinedClass::String);

  addPredefined("StateSelect", PredefinedClass::StateSelect,
                {"never", "avoid", "default", "prefer", "always"});

  addPredefined("AssertionLevel", PredefinedClass::AssertionLevel,
                {"error", "warning"});

  addPredefined("ExternalObject", PredefinedClass::ExternalObject);
  addPredefined("Connections", PredefinedClass::Connections);
  addPredefined("Clock", PredefinedClass::Clock);
}

void ClassTree::collectVisibleClassNames(
    ClassNode *scope, llvm::SmallVectorImpl<std::string> &names) {
  for (ClassNode *node = scope; node; node = node->getParent()) {
    for (const std::unique_ptr<ClassNode> &child : node->getChildren()) {
      names.push_back(child->getName().str());
    }

    // The lookup stops at the encapsulated classes, except for the
    // predefined ones.
    if (node->isEncapsulated()) {
      for (const std::unique_ptr<ClassNode> &child : root->getChildren()) {
        if (child->isPredefined()) {
          names.push_back(child->getName().str());
        }
      }

      return;
    }
  }
}

std::optional<std::string> ClassTree::add(const StoredDefinition &file) {
  ClassNode *target = root.get();

  if (const auto &within = file.getWithin(); within && !within->parts.empty()) {
    llvm::SmallVector<llvm::StringRef> path;

    for (const std::string &part : within->parts) {
      path.push_back(part);
    }

    target = getClassByPath(path);

    if (!target) {
      return within->toString();
    }
  }

  for (const Child<ClassDefinition> &classDefinition : file.getClasses()) {
    auto child = std::make_unique<ClassNode>(classDefinition->getName().str(),
                                             target, classDefinition.get());

    if (target->isRoot()) {
      collectRequiredVersions(*classDefinition);
    }

    if (ClassNode *added = target->addChild(std::move(child))) {
      added->populate();
      userClasses.push_back(added);
    } else {
      duplicateClasses.push_back(classDefinition.get());
    }
  }

  return std::nullopt;
}

ClassNode *ClassTree::getClassByPath(llvm::ArrayRef<llvm::StringRef> path) {
  ClassNode *node = root.get();

  for (llvm::StringRef part : path) {
    node = getChild(node, part);

    if (!node) {
      return nullptr;
    }
  }

  return node;
}

void ClassTree::setLibraries(std::vector<std::string> paths,
                             LibraryLoader loader) {
  libraryPaths = std::move(paths);
  libraryLoader = std::move(loader);
}

ClassNode *ClassTree::getChild(ClassNode *classNode, llvm::StringRef name) {
  if (ClassNode *child = classNode->getChild(name)) {
    return child;
  }

  if (classNode->isRoot()) {
    return loadLibrary(name);
  }

  auto it = classNode->unloadedFiles.find(name);

  if (it == classNode->unloadedFiles.end()) {
    return nullptr;
  }

  std::string file = std::move(it->second);
  classNode->unloadedFiles.erase(it);
  return loadClass(classNode, name, file);
}

void ClassTree::loadChildren(ClassNode *classNode) {
  std::vector<std::string> names;

  for (const auto &entry : classNode->unloadedFiles) {
    names.push_back(entry.getKey().str());
  }

  // The order of the map is not deterministic.
  llvm::sort(names);

  for (const std::string &name : names) {
    getChild(classNode, name);
  }
}

ClassNode *ClassTree::loadLibrary(llvm::StringRef name) {
  auto requirement = requiredVersions.find(name);
  bool isRequired = requirement != requiredVersions.end();

  if ((libraryPaths.empty() && !isRequired) ||
      !searchedLibraries.insert(name).second) {
    return nullptr;
  }

  llvm::StringRef requiredVersion =
      isRequired ? llvm::StringRef(requirement->second.first) : "";

  std::vector<LibraryCandidate> candidates;

  for (const std::string &path : libraryPaths) {
    findLibraryCandidates(path, name, candidates);
  }

  if (candidates.empty()) {
    if (isRequired) {
      libraryIssues.push_back(
          {"can't find the library '" + name.str() +
               (requiredVersion.empty() ? "" : " " + requiredVersion.str()) +
               "' in the directories given by '--modelica-path'",
           requirement->second.second});
    }

    return nullptr;
  }

  // Prefer the required version, and then the first library being found.
  const LibraryCandidate *candidate = &candidates.front();

  if (!requiredVersion.empty()) {
    auto match = llvm::find_if(candidates, [&](const auto &current) {
      return current.version == requiredVersion;
    });

    if (match != candidates.end()) {
      candidate = &*match;
    }
  }

  ClassNode *library = loadClass(root.get(), name, candidate->file);

  if (!library) {
    return nullptr;
  }

  // The names of the files and of the directories may not include the version.
  std::string version = candidate->version;

  if (version.empty()) {
    version = getLibraryVersion(*library->getDefinition());
  }

  if (!requiredVersion.empty() && !version.empty() &&
      version != requiredVersion) {
    libraryIssues.push_back({"the version " + requiredVersion.str() +
                                 " of the library '" + name.str() +
                                 "' is required, but the version " + version +
                                 " is used",
                             requirement->second.second});
  }

  return library;
}

ClassNode *ClassTree::loadClass(ClassNode *parent, llvm::StringRef name,
                                llvm::StringRef file) {
  const StoredDefinition *storedDefinition = libraryLoader(file);

  if (!storedDefinition) {
    libraryErrors = true;
    return nullptr;
  }

  for (const Child<ClassDefinition> &definition :
       storedDefinition->getClasses()) {
    if (definition->getName() != name) {
      continue;
    }

    if (parent->isRoot()) {
      collectRequiredVersions(*definition);
    }

    ClassNode *result = parent->addChild(
        std::make_unique<ClassNode>(name.str(), parent, definition.get()));

    result->library = true;
    result->populate();

    if (llvm::sys::path::filename(file) == packageFileName) {
      findNestedFiles(llvm::sys::path::parent_path(file),
                      result->unloadedFiles);
    }

    return result;
  }

  libraryIssues.push_back(
      {"the class '" + name.str() + "' is not defined by its file",
       storedDefinition->getLocation()});

  return nullptr;
}

void ClassTree::collectRequiredVersions(const ClassDefinition &definition) {
  const Argument *uses =
      findArgument(definition.getDescription().annotation.get(), "uses");

  const ClassModification *libraries = getClassModification(uses);

  if (!libraries) {
    return;
  }

  for (const Child<Argument> &argument : libraries->getArguments()) {
    auto library = argument->dyn_cast<ElementModification>();

    if (library && library->getName().parts.size() == 1) {
      // The first requirement takes the precedence.
      requiredVersions.try_emplace(
          library->getName().parts[0],
          getStringArgument(getClassModification(library), "version"),
          library->getLocation());
    }
  }
}

std::optional<Element> ClassTree::lookupLocal(ClassNode *classNode,
                                              llvm::StringRef name,
                                              bool includeInherited) {
  if (!classNode) {
    return std::nullopt;
  }

  const ClassDefinition *definition = classNode->getDefinition();

  // The elements of a short class definition are the ones of its base class.
  if (definition && definition->getForm() == ClassDefinition::Form::Short) {
    if (!includeInherited) {
      return std::nullopt;
    }

    if (auto element = lookupLocal(getShortClassBase(classNode), name, true)) {
      return element;
    }

    // Libraries commonly refer to elements of replaceable classes that are
    // not part of the constraining interface, in which case the declared
    // class is used.
    if (definition->getConstrainingClause()) {
      return lookupLocal(
          resolveClass(classNode->getParent(), definition->getBaseClass()),
          name, true);
    }

    return std::nullopt;
  }

  if (ClassNode *child = getChild(classNode, name)) {
    Element element;
    element.kind = Element::Kind::Class;
    element.classNode = child;
    element.owner = classNode;
    return element;
  }

  if (auto it = classNode->getComponents().find(name);
      it != classNode->getComponents().end()) {
    return it->second;
  }

  if (!includeInherited) {
    return std::nullopt;
  }

  std::pair<ClassNode *, const void *> key(classNode, &inheritedLookupTag);

  if (!activeLookups.insert(key).second) {
    return std::nullopt;
  }

  std::optional<Element> result;

  for (const ExtendsClause *clause : classNode->getExtendsClauses()) {
    ClassNode *baseClass = resolveExtends(classNode, *clause);

    if (!baseClass || !(result = lookupLocal(baseClass, name, true))) {
      continue;
    }

    // Inherited elements are accessed through the most derived class.
    result->accessScope = classNode;

    // Elements redeclared by the modification of the extends-clause
    // are replaced by the new declaration, whose names are
    // resolved in the scope of the modification.
    if (clause->getClassModification()) {
      for (const Child<Argument> &argument :
           clause->getClassModification()->getArguments()) {
        auto redeclaration = argument->dyn_cast<ElementRedeclaration>();

        if (!redeclaration || !redeclaration->isRedeclare()) {
          continue;
        }

        if (auto componentClause =
                redeclaration->getElement()->dyn_cast<ComponentClause>();
            componentClause && result->isComponent() &&
            componentClause->getDeclarations()[0]->getName() == name) {
          result->clause = componentClause;
          result->declaration = componentClause->getDeclarations()[0].get();
          result->owner = classNode;
          result->accessScope = nullptr;
        }

        if (auto classDefinition =
                redeclaration->getElement()->dyn_cast<ClassDefinition>();
            classDefinition && result->isClass() &&
            classDefinition->getName() == name) {
          result->classNode = getRedeclaredClass(*classDefinition, classNode);
          result->owner = classNode;
          result->accessScope = nullptr;
        }
      }
    }

    break;
  }

  // A class-extends redeclaration inherits from the class it redeclares.
  if (!result && classNode->getDefinition() &&
      classNode->getDefinition()->getForm() ==
          ClassDefinition::Form::ClassExtends) {
    if ((result = lookupLocal(getInheritedClass(classNode), name, true))) {
      result->accessScope = classNode;
    }
  }

  activeLookups.erase(key);
  return result;
}

std::optional<Element> ClassTree::lookupInImports(ClassNode *classNode,
                                                  llvm::StringRef name) {
  for (const ImportClause *importClause : classNode->getImports()) {
    const Name &importedName = importClause->getName();

    switch (importClause->getForm()) {
    case ImportClause::Form::Qualified:
      if (importedName.parts.back() == name) {
        return lookup(root.get(), importedName);
      }

      break;

    case ImportClause::Form::Renaming:
      if (importClause->getAlias() == name) {
        return lookup(root.get(), importedName);
      }

      break;

    case ImportClause::Form::Unqualified:
      if (ClassNode *package = resolveClass(root.get(), importedName)) {
        if (auto element = lookupLocal(package, name, true)) {
          return element;
        }
      }

      break;

    case ImportClause::Form::Multiple:
      if (llvm::is_contained(importClause->getImportedNames(), name)) {
        if (ClassNode *package = resolveClass(root.get(), importedName)) {
          return lookupLocal(package, name, true);
        }
      }

      break;
    }
  }

  return std::nullopt;
}

std::optional<Element> ClassTree::lookup(ClassNode *scope,
                                         llvm::StringRef name) {
  for (ClassNode *classNode = scope; classNode;
       classNode = classNode->getParent()) {
    if (auto element = lookupLocal(classNode, name, true)) {
      return element;
    }

    if (auto element = lookupInImports(classNode, name)) {
      return element;
    }

    // Lookup within encapsulated classes stops at their boundary, except for
    // the predefined classes.
    if (classNode->isEncapsulated()) {
      if (ClassNode *predefined = root->getChild(name);
          predefined && predefined->isPredefined()) {
        Element element;
        element.classNode = predefined;
        element.owner = root.get();
        return element;
      }

      return std::nullopt;
    }
  }

  return std::nullopt;
}

std::optional<Element> ClassTree::lookup(ClassNode *scope, const Name &name) {
  if (name.parts.empty()) {
    return std::nullopt;
  }

  std::optional<Element> element =
      name.global ? lookupLocal(root.get(), name.parts[0], false)
                  : lookup(scope, name.parts[0]);

  for (size_t i = 1; element && i < name.parts.size(); ++i) {
    element = lookupMember(getElementClass(*element), name.parts[i]);
  }

  return element;
}

std::optional<Element> ClassTree::lookupMember(ClassNode *classNode,
                                               llvm::StringRef name) {
  return lookupLocal(classNode, name, true);
}

ClassNode *ClassTree::resolveClass(ClassNode *scope, const Name &name) {
  auto element = lookup(scope, name);

  if (!element || !element->isClass()) {
    return nullptr;
  }

  return element->classNode;
}

ClassNode *ClassTree::getElementClass(const Element &element) {
  if (element.isComponent()) {
    return getComponentClass(element);
  }

  return element.classNode;
}

ClassNode *ClassTree::getComponentClass(const Element &component) {
  // The declared class of replaceable components is used, rather than the
  // constraining one: being a subtype of the constraining class, it leads to
  // the same types of values, while allowing the access to the elements not
  // belonging to the constraining interface, which libraries commonly rely
  // upon.
  const Name &typeName = component.clause->getTypeSpecifier();

  // The types of inherited components are resolved in the derived class
  // first, so that its redeclarations of replaceable classes are used. This
  // approximates the lookup in the instance tree.
  if (component.accessScope && component.accessScope != component.owner &&
      !typeName.global) {
    if (ClassNode *result = resolveClass(component.accessScope, typeName)) {
      return result;
    }
  }

  return resolveClass(component.owner, typeName);
}

ClassNode *ClassTree::getShortClassBase(ClassNode *classNode) {
  const ClassDefinition *definition = classNode->getDefinition();

  if (!definition || definition->getForm() != ClassDefinition::Form::Short) {
    return nullptr;
  }

  std::pair<ClassNode *, const void *> key(classNode, &shortClassTag);

  if (!activeLookups.insert(key).second) {
    return nullptr;
  }

  // The base class is looked up in the scope enclosing the definition.
  const Name &baseName =
      definition->getConstrainingClause()
          ? definition->getConstrainingClause()->getTypeSpecifier()
          : definition->getBaseClass();

  ClassNode *result = resolveClass(classNode->getParent(), baseName);
  activeLookups.erase(key);
  return result;
}

ClassNode *ClassTree::resolveExtends(ClassNode *classNode,
                                     const ExtendsClause &clause) {
  std::pair<ClassNode *, const void *> key(classNode, &clause);

  if (!activeLookups.insert(key).second) {
    return nullptr;
  }

  // The base class is looked up without considering the inherited elements
  // of the class, as the result must not depend on them.
  const Name &name = clause.getBaseClass();
  std::optional<Element> element;

  if (name.global) {
    element = lookupLocal(root.get(), name.parts[0], false);
  } else {
    element = lookupLocal(classNode, name.parts[0], false);

    if (!element) {
      element = lookupInImports(classNode, name.parts[0]);
    }

    if (!element && !classNode->isEncapsulated()) {
      element = lookup(classNode->getParent(), name.parts[0]);
    }
  }

  for (size_t i = 1; element && i < name.parts.size(); ++i) {
    element = lookupMember(getElementClass(*element), name.parts[i]);
  }

  activeLookups.erase(key);

  if (!element || !element->isClass()) {
    return nullptr;
  }

  return element->classNode;
}

ClassNode *ClassTree::getInheritedClass(ClassNode *classNode) {
  ClassNode *parent = classNode->getParent();

  if (!parent) {
    return nullptr;
  }

  std::pair<ClassNode *, const void *> key(classNode, &inheritedClassTag);

  if (!activeLookups.insert(key).second) {
    return nullptr;
  }

  ClassNode *result = nullptr;

  for (const ExtendsClause *clause : parent->getExtendsClauses()) {
    if (ClassNode *baseClass = resolveExtends(parent, *clause)) {
      if (auto element = lookupLocal(baseClass, classNode->getName(), true);
          element && element->isClass()) {
        result = element->classNode;
        break;
      }
    }
  }

  activeLookups.erase(key);
  return result;
}

ClassNode *ClassTree::getRedeclaredClass(const ClassDefinition &definition,
                                         ClassNode *classNode) {
  std::unique_ptr<ClassNode> &node = redeclaredClasses[&definition];

  if (!node) {
    // The redeclared class is resolved in the scope of the class whose
    // extends-clause contains the modification.
    node = std::make_unique<ClassNode>(definition.getName().str(), classNode,
                                       &definition);

    node->populate();
  }

  return node.get();
}

llvm::SmallVector<ClassNode *> ClassTree::getBaseClasses(ClassNode *classNode) {
  llvm::SmallVector<ClassNode *> result;

  for (const ExtendsClause *clause : classNode->getExtendsClauses()) {
    if (ClassNode *baseClass = resolveExtends(classNode, *clause)) {
      result.push_back(baseClass);
    }
  }

  // A class-extends redeclaration inherits from the class it redeclares.
  if (const ClassDefinition *definition = classNode->getDefinition();
      definition &&
      definition->getForm() == ClassDefinition::Form::ClassExtends) {
    if (ClassNode *inherited = getInheritedClass(classNode)) {
      result.push_back(inherited);
    }
  }

  return result;
}

void ClassTree::collectComponents(ClassNode *classNode,
                                  llvm::SmallVectorImpl<Element> &components) {
  if (!classNode || !classNode->getDefinition()) {
    return;
  }

  const ClassDefinition *definition = classNode->getDefinition();

  if (definition->getForm() == ClassDefinition::Form::Short) {
    collectComponents(getShortClassBase(classNode), components);
    return;
  }

  // The class inherited by a class-extends redeclaration comes first.
  if (definition->getForm() == ClassDefinition::Form::ClassExtends) {
    collectComponents(getInheritedClass(classNode), components);
  }

  // Inherited elements are placed at the position of the extends-clause,
  // preserving the declaration order.
  for (const Child<Node> &element : definition->getElements()) {
    if (auto extendsClause = element->dyn_cast<ExtendsClause>()) {
      collectComponents(resolveExtends(classNode, *extendsClause), components);
      continue;
    }

    if (auto clause = element->dyn_cast<ComponentClause>()) {
      for (const Child<ComponentDeclaration> &declaration :
           clause->getDeclarations()) {
        components.push_back(
            classNode->getComponents().lookup(declaration->getName()));
      }
    }
  }
}

llvm::SmallVector<ClassNode *>
ClassTree::getOperatorFunctions(ClassNode *record, llvm::StringRef name) {
  llvm::SmallVector<ClassNode *> result;
  auto element = lookupMember(record, name);

  if (!element || !element->isClass() || !element->classNode->getDefinition()) {
    return result;
  }

  ClassNode *operatorNode = element->classNode;
  auto restriction = operatorNode->getDefinition()->getRestriction();

  if (restriction == ast::modelica::ClassRestriction::OperatorFunction ||
      restriction == ast::modelica::ClassRestriction::Function) {
    result.push_back(operatorNode);
    return result;
  }

  if (restriction != ast::modelica::ClassRestriction::Operator) {
    return result;
  }

  for (const auto &child : operatorNode->getChildren()) {
    if (const auto *definition = child->getDefinition();
        definition && definition->getRestriction() ==
                          ast::modelica::ClassRestriction::Function) {
      result.push_back(child.get());
    }
  }

  return result;
}
} // namespace marco::import::modelica
