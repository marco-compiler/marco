#include "marco/Frontend/Passes/SingleModelVerifier.h"
#include "marco/Dialect/BaseModelica/IR/Dialect.h"

namespace marco::frontend {
SingleModelVerifierPass::SingleModelVerifierPass(llvm::StringRef modelName)
    : modelName(modelName.str()) {}

void SingleModelVerifierPass::runOnOperation() {
  llvm::SmallVector<mlir::bmodelica::ModelOp, 1> modelOps;

  // The models may be nested within packages.
  getOperation().walk(
      [&](mlir::bmodelica::ModelOp modelOp) { modelOps.push_back(modelOp); });

  if (modelOps.size() > 1) {
    // Not using emitOpError, which would attach the whole model as a note.
    mlir::emitError(modelOps[1].getLoc())
        << "only one model can be compiled, but both '"
        << modelOps[0].getSymName() << "' and '" << modelOps[1].getSymName()
        << "' have been found";

    return signalPassFailure();
  }

  if (!modelName.empty() &&
      (modelOps.empty() || modelOps[0].getSymName() != modelName)) {
    mlir::emitError(getOperation().getLoc())
        << "the model '" << modelName << "' has not been found";

    return signalPassFailure();
  }

  markAllAnalysesPreserved();
}
} // namespace marco::frontend
