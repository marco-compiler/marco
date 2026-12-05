#ifndef MARCO_FRONTEND_PASSES_SINGLEMODELVERIFIER_H
#define MARCO_FRONTEND_PASSES_SINGLEMODELVERIFIER_H

#include "mlir/IR/BuiltinOps.h"
#include "mlir/Pass/Pass.h"

namespace marco::frontend {
/// A verification pass to check that a module in Base Modelica, which may
/// originate from several files, has no more than one model. If a model name
/// is given, the model must also be the one with that name.
class SingleModelVerifierPass
    : public mlir::PassWrapper<SingleModelVerifierPass,
                               mlir::OperationPass<mlir::ModuleOp>> {
public:
  explicit SingleModelVerifierPass(llvm::StringRef modelName = "");

  void runOnOperation() override;

private:
  std::string modelName;
};
} // namespace marco::frontend

#endif // MARCO_FRONTEND_PASSES_SINGLEMODELVERIFIER_H
