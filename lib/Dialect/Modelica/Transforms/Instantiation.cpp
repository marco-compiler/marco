#include "marco/Dialect/Modelica/Transforms/Instantiation.h"
#include "marco/Dialect/Modelica/IR/Dialect.h"
#include "marco/Dialect/Modelica/Transforms/Instantiation/Instantiator.h"
#include "mlir/IR/Diagnostics.h"

namespace mlir::modelica {
#define GEN_PASS_DEF_INSTANTIATIONPASS
#include "marco/Dialect/Modelica/Transforms/Passes.h.inc"
} // namespace mlir::modelica

using namespace ::mlir::modelica;

namespace {
class InstantiationPass final
    : public mlir::modelica::impl::InstantiationPassBase<InstantiationPass> {
public:
  using InstantiationPassBase<InstantiationPass>::InstantiationPassBase;

  void runOnOperation() override {
    mlir::ModuleOp moduleOp = getOperation();

    // Errors may be reported also by the lookups that don't stop the
    // instantiation.
    bool hasErrors = false;

    mlir::ScopedDiagnosticHandler handler(
        &getContext(), [&](mlir::Diagnostic &diagnostic) {
          if (diagnostic.getSeverity() == mlir::DiagnosticSeverity::Error) {
            hasErrors = true;
          }

          return mlir::failure();
        });

    instantiation::Instantiator instantiator(moduleOp);

    // The class definitions are erased also when no Modelica model has to be
    // instantiated, as they would be after an instantiation.
    if (mlir::failed(instantiator.instantiateModel(modelName)) || hasErrors) {
      return signalPassFailure();
    }

    instantiator.eraseClasses();
  }
};
} // namespace
