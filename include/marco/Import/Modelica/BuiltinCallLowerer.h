#ifndef MARCO_IMPORT_MODELICA_BUILTINCALLLOWERER_H
#define MARCO_IMPORT_MODELICA_BUILTINCALLLOWERER_H

#include "marco/AST/Modelica/AST.h"
#include "marco/Import/Modelica/BridgeInterface.h"
#include "marco/Import/Modelica/Lowerer.h"

namespace marco::import::modelica {
class BuiltinCallLowerer : public Lowerer {
public:
  explicit BuiltinCallLowerer(BridgeInterface *bridge);

  [[nodiscard]] std::optional<mlir::FailureOr<llvm::SmallVector<mlir::Value>>>
  lowerBuiltinCall(const ast::modelica::Call &call) override;

  [[nodiscard]] mlir::FailureOr<mlir::Value>
  lowerArrayFor(const ast::modelica::Call &call) override;

  /// Get the names of the built-in functions, as suggestions for the unknown
  /// functions. The list must be kept in sync with 'lowerBuiltinCall'.
  static llvm::ArrayRef<llvm::StringRef> getBuiltinFunctionNames();

private:
  /// Lower an iterator-based expression (array constructor or reduction),
  /// creating the operation through the given callback once the ranges are
  /// lowered.
  mlir::FailureOr<mlir::Value> lowerIteratorExpression(
      const ast::modelica::Call &call,
      llvm::function_ref<mlir::Operation *(llvm::ArrayRef<mlir::Value> ranges)>
          createOp,
      llvm::function_ref<mlir::Type(llvm::ArrayRef<mlir::Value> ranges,
                                    mlir::Type yieldedType)>
          getResultType);

  /// Lower a reduction expression.
  mlir::FailureOr<mlir::Value>
  lowerReduction(const ast::modelica::Call &call,
                 mlir::modelica::ReductionKind kind);
};
} // namespace marco::import::modelica

#endif // MARCO_IMPORT_MODELICA_BUILTINCALLLOWERER_H
