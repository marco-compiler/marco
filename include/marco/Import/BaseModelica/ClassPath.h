#ifndef MARCO_IMPORT_BASEMODELICA_CLASSPATH_H
#define MARCO_IMPORT_BASEMODELICA_CLASSPATH_H

#include "marco/AST/BaseModelica/AST.h"
#include "llvm/ADT/DenseMapInfo.h"

namespace marco::import::bmodelica {
class ClassPath {
public:
  class Scope {
  public:
    Scope(ClassPath &path);

    ~Scope();

  private:
    ClassPath *path;
    size_t size;
  };

  bool operator==(const ClassPath &other) const;

  bool operator!=(const ClassPath &other) const;

  bool operator<(const ClassPath &other) const;

  llvm::ArrayRef<const ast::bmodelica::Class *> get() const;

  size_t size() const;

  void append(const ast::bmodelica::Class &cls);

  const ast::bmodelica::Class &getLeaf() const;

private:
  std::vector<const ast::bmodelica::Class *> path;
};
} // namespace marco::import::bmodelica

namespace llvm {
template <>
struct DenseMapInfo<marco::import::bmodelica::ClassPath> {
  static inline marco::import::bmodelica::ClassPath getEmptyKey() { return {}; }

  static inline marco::import::bmodelica::ClassPath getTombstoneKey() {
    return {};
  }

  static unsigned getHashValue(const marco::import::bmodelica::ClassPath &val) {
    return llvm::hash_value(val.get());
  }

  static bool isEqual(const marco::import::bmodelica::ClassPath &lhs,
                      const marco::import::bmodelica::ClassPath &rhs) {
    return lhs == rhs;
  }
};
} // namespace llvm

#endif // MARCO_IMPORT_BASEMODELICA_CLASSPATH_H
