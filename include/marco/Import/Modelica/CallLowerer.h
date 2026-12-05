#ifndef MARCO_IMPORT_MODELICA_CALLLOWERER_H
#define MARCO_IMPORT_MODELICA_CALLLOWERER_H

#include "marco/AST/Modelica/AST.h"
#include "marco/Import/Modelica/BridgeInterface.h"
#include "marco/Import/Modelica/Lowerer.h"

namespace marco::import::modelica {
class CallLowerer : public Lowerer {
public:
  explicit CallLowerer(BridgeInterface *bridge);

  [[nodiscard]] mlir::FailureOr<llvm::SmallVector<mlir::Value>>
  lower(const ast::modelica::Call &call) override;

  [[nodiscard]] mlir::FailureOr<std::optional<mlir::Value>>
  lowerOverloadedOperator(llvm::StringRef name, mlir::ValueRange operands,
                          mlir::Location location) override;

protected:
  using Lowerer::lower;

private:
  /// Get the types of the outputs of a function.
  mlir::FailureOr<llvm::SmallVector<mlir::Type>>
  getFunctionResultTypes(ClassNode *function, mlir::Location location);

  /// Get whether the arguments match the inputs of a function, the positional
  /// ones first and then the named ones.
  bool matchesInputs(ClassNode *function, mlir::ValueRange args,
                     llvm::ArrayRef<llvm::StringRef> argNames);

  /// Get whether a class is an external object.
  bool isExternalObject(ClassNode *classNode);
};
} // namespace marco::import::modelica

#endif // MARCO_IMPORT_MODELICA_CALLLOWERER_H
