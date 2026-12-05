#ifndef MARCO_IMPORT_MODELICA_LOWERINGCONTEXT_H
#define MARCO_IMPORT_MODELICA_LOWERINGCONTEXT_H

#include "marco/AST/Modelica/AST.h"
#include "marco/Import/Modelica/ClassTree.h"
#include "marco/Import/Modelica/TypeCache.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/MLIRContext.h"
#include <optional>
#include <string>

namespace marco::import::modelica {
/// State shared by the lowerers of the Modelica AST.
class LoweringContext {
public:
  explicit LoweringContext(mlir::MLIRContext &context);

  mlir::OpBuilder &getBuilder();

  ClassTree &getClassTree();

  /// Get the class whose scope is used to resolve the names of the
  /// expressions being lowered.
  ClassNode *getScope() const;

  /// Set the class whose scope is used to resolve the names. The lowering of
  /// a class sets it, restoring the previous one at the end.
  void setScope(ClassNode *scope);

  /// Get the location corresponding to a range of the source code.
  mlir::Location getLocation(const SourceRange &range);

  /// Emit an error and return failure.
  mlir::LogicalResult emitError(mlir::Location location,
                                const llvm::Twine &message);

  /// Record that an error has been reported, also by MLIR, as by the type
  /// inference of the operations.
  void recordError();

  /// Get whether any error has been reported.
  bool hasErrors() const;

  /// Iterators visible in the current scope.
  void pushIterator(llvm::StringRef name, mlir::Value value);
  void popIterator();
  mlir::Value lookupIterator(llvm::StringRef name) const;

  /// Get the names of the iterators visible in the current scope.
  llvm::SmallVector<llvm::StringRef> getIteratorNames() const;

  /// Arrays being subscripted, the innermost one last, used to lower 'end'.
  void pushSubscriptedArray(mlir::Value array, unsigned dimension);
  void popSubscriptedArray();

  /// Get the innermost array being subscripted, together with the dimension
  /// the subscript refers to, if any.
  std::optional<std::pair<mlir::Value, unsigned>> getSubscriptedArray() const;

  /// Get the types of the classes and of the components computed so far.
  TypeCache &getTypeCache();

private:
  /// The builder creating the operations, whose insertion point is moved by
  /// the lowerers.
  mlir::OpBuilder builder;

  /// The classes of all the files, with their elements.
  ClassTree classTree;

  /// The class whose scope is used to resolve the names.
  ClassNode *scope = nullptr;

  /// Whether any error has been reported.
  bool hadErrors = false;

  /// The iterators visible in the current scope, by name, the innermost ones
  /// last.
  llvm::SmallVector<std::pair<std::string, mlir::Value>> iterators;

  /// The arrays being subscripted, the innermost one last, with the dimension
  /// the subscript refers to.
  llvm::SmallVector<std::pair<mlir::Value, unsigned>> subscriptedArrays;

  /// The types computed so far.
  TypeCache typeCache;
};
} // namespace marco::import::modelica

#endif // MARCO_IMPORT_MODELICA_LOWERINGCONTEXT_H
