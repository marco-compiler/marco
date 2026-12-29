#ifndef MARCO_IMPORT_MODELICA_BRIDGE_H
#define MARCO_IMPORT_MODELICA_BRIDGE_H

#include "marco/AST/Modelica/AST.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/MLIRContext.h"
#include "llvm/ADT/StringRef.h"
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace marco::import::modelica {
/// Lowering of the Modelica AST to the class-level operations of the Modelica
/// dialect. The files are merged into a single class tree, and all its classes
/// are lowered. The names are kept as written in the source code, while the
/// types of the values are determined by looking up the declarations of the
/// referenced elements. Each kind of node is lowered by its own lowerer.
class Bridge {
private:
  class Impl;
  std::unique_ptr<Impl> impl;

public:
  /// Function parsing a file of a library. The AST must outlive the bridge. A
  /// null pointer is returned if the file can't be parsed.
  using LibraryLoader =
      std::function<const ast::modelica::StoredDefinition *(llvm::StringRef)>;

  explicit Bridge(mlir::MLIRContext &context);

  ~Bridge();

  /// Add a parsed file. Files with a within-clause must be added after the
  /// file defining the enclosing package. The AST must outlive the bridge.
  mlir::LogicalResult addFile(const ast::modelica::StoredDefinition &file);

  /// Set the ordered list of directories containing the libraries. Their files
  /// are loaded only when needed.
  void setLibraries(std::vector<std::string> paths, LibraryLoader loader);

  /// Lower all the classes of the added files into the given module, together
  /// with the ones of the libraries they need. The model to be simulated is
  /// needed too, if its name is not empty. The classes whose lowering
  /// fails are reported through the diagnostics of the context and omitted
  /// from the module, and failure is returned.
  mlir::LogicalResult lower(mlir::ModuleOp module,
                            llvm::StringRef modelName = "");
};
} // namespace marco::import::modelica

#endif // MARCO_IMPORT_MODELICA_BRIDGE_H
