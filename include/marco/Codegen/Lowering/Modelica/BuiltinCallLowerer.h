#ifndef MARCO_CODEGEN_LOWERING_MODELICA_BUILTINCALLLOWERER_H
#define MARCO_CODEGEN_LOWERING_MODELICA_BUILTINCALLLOWERER_H

#include "marco/AST/Modelica/AST.h"
#include "marco/Codegen/Lowering/Modelica/BridgeInterface.h"
#include "marco/Codegen/Lowering/Modelica/Lowerer.h"

namespace marco::codegen::lowering::modelica {
class BuiltinCallLowerer : public Lowerer {
public:
  explicit BuiltinCallLowerer(BridgeInterface *bridge);

  [[nodiscard]] std::optional<mlir::FailureOr<llvm::SmallVector<mlir::Value>>>
  lowerBuiltinCall(const ast::modelica::Call &call) override;

  [[nodiscard]] mlir::FailureOr<mlir::Value>
  lowerArrayFor(const ast::modelica::Call &call) override;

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
} // namespace marco::codegen::lowering::modelica

#endif // MARCO_CODEGEN_LOWERING_MODELICA_BUILTINCALLLOWERER_H
