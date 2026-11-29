#include "marco/Dialect/BaseModelica/Transforms/ReadOnlyVariablesPropagation.h"
#include "marco/Dialect/BaseModelica/IR/Dialect.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Threading.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/StringMap.h"
#include <functional>

namespace mlir::bmodelica {
#define GEN_PASS_DEF_READONLYVARIABLESPROPAGATIONPASS
#include "marco/Dialect/BaseModelica/Transforms/Passes.h.inc"
} // namespace mlir::bmodelica

using namespace ::mlir::bmodelica;

namespace {
class ReadOnlyVariablesPropagationPass
    : public mlir::bmodelica::impl::ReadOnlyVariablesPropagationPassBase<
          ReadOnlyVariablesPropagationPass> {
public:
  using ReadOnlyVariablesPropagationPassBase ::
      ReadOnlyVariablesPropagationPassBase;

  void runOnOperation() override {
    llvm::SmallVector<ModelOp, 1> modelOps;

    getOperation()->walk([&](ModelOp modelOp) { modelOps.push_back(modelOp); });

    for (ModelOp modelOp : modelOps) {
      if (mlir::failed(processModelOp(modelOp))) {
        return signalPassFailure();
      }
    }
  }

private:
  llvm::DenseSet<llvm::StringRef> getIgnoredVariableNames() const;

  mlir::LogicalResult processModelOp(ModelOp modelOp);
};
} // namespace

llvm::DenseSet<llvm::StringRef>
ReadOnlyVariablesPropagationPass::getIgnoredVariableNames() const {
  llvm::DenseSet<llvm::StringRef> result;
  llvm::SmallVector<llvm::StringRef> names;
  llvm::StringRef(ignoredVariables).split(names, ',');
  result.insert(names.begin(), names.end());
  return result;
}

mlir::LogicalResult
ReadOnlyVariablesPropagationPass::processModelOp(ModelOp modelOp) {
  mlir::SymbolTable symbolTable(modelOp);

  llvm::DenseSet<llvm::StringRef> nonPropagatableVariables =
      getIgnoredVariableNames();

  // Collect the binding equations for faster lookup.
  llvm::StringMap<BindingEquationOp> bindingEquations;

  for (BindingEquationOp bindingEquationOp :
       modelOp.getOps<BindingEquationOp>()) {
    bindingEquations[bindingEquationOp.getVariable()] = bindingEquationOp;
  }

  // Get the binding equation to be propagated in place of a read, if any.
  auto getPropagatedBinding = [&](VariableGetOp getOp) -> BindingEquationOp {
    if (nonPropagatableVariables.contains(getOp.getVariable())) {
      // The variable has been explicitly set as ignored.
      return nullptr;
    }

    // Check if there is a binding equation for the variable.
    auto bindingEquationIt = bindingEquations.find(getOp.getVariable());

    if (bindingEquationIt == bindingEquations.end()) {
      return nullptr;
    }

    BindingEquationOp bindingEquationOp = bindingEquationIt->getValue();

    // Get the variable declaration.
    auto variable = symbolTable.lookup<VariableOp>(getOp.getVariable());

    if (!variable.isReadOnly()) {
      // Writable variables can't be propagated.
      return nullptr;
    }

    // The binding may have another type, like with 'parameter Real p = 1',
    // and the users must keep seeing the type of the variable. Only scalars
    // can be converted, so the other variables are not propagated.
    auto yieldOp = mlir::cast<YieldOp>(
        bindingEquationOp.getBodyRegion().back().getTerminator());

    mlir::Type bindingType = yieldOp.getValues()[0].getType();
    mlir::Type variableType = getOp.getResult().getType();

    if (bindingType != variableType &&
        (!isScalar(bindingType) || !isScalar(variableType))) {
      return nullptr;
    }

    return bindingEquationOp;
  };

  // Replace the reads within a region with the values of the bindings.
  auto propagate = [&](mlir::Region &region) {
    mlir::OpBuilder builder(region.getContext());
    llvm::SmallVector<VariableGetOp> getOps;

    region.walk([&](VariableGetOp getOp) { getOps.push_back(getOp); });

    for (VariableGetOp getOp : getOps) {
      BindingEquationOp bindingEquationOp = getPropagatedBinding(getOp);

      if (!bindingEquationOp) {
        continue;
      }

      // Clone the operations used to obtain the replacement value.
      builder.setInsertionPoint(getOp);
      mlir::IRMapping mapping;

      for (auto &op : bindingEquationOp.getBodyRegion().getOps()) {
        if (!mlir::isa<YieldOp>(op)) {
          builder.clone(op, mapping);
        }
      }

      // Get the value to be used as replacement.
      auto yieldOp = mlir::cast<YieldOp>(
          bindingEquationOp.getBodyRegion().back().getTerminator());

      mlir::Value replacement = mapping.lookup(yieldOp.getValues()[0]);
      mlir::Type variableType = getOp.getResult().getType();

      if (replacement.getType() != variableType) {
        replacement =
            builder.create<CastOp>(getOp.getLoc(), variableType, replacement);
      }

      // Perform the replacement.
      getOp.replaceAllUsesWith(replacement);
      getOp->erase();
    }
  };

  // The bindings are both modified and cloned, so they are processed
  // sequentially. The ones being read are processed first, so that their
  // bodies are cloned already propagated.
  llvm::DenseSet<mlir::Operation *> visitedBindings;

  std::function<void(BindingEquationOp)> processBinding =
      [&](BindingEquationOp bindingEquationOp) {
        if (!visitedBindings.insert(bindingEquationOp).second) {
          return;
        }

        bindingEquationOp.walk([&](VariableGetOp getOp) {
          if (BindingEquationOp dependency = getPropagatedBinding(getOp)) {
            processBinding(dependency);
          }
        });

        propagate(bindingEquationOp.getBodyRegion());
      };

  for (BindingEquationOp bindingEquationOp :
       modelOp.getOps<BindingEquationOp>()) {
    processBinding(bindingEquationOp);
  }

  // The other regions only read the bindings, so they are processed in
  // parallel.
  llvm::SmallVector<mlir::Region *> regions;

  for (auto &op : modelOp.getOps()) {
    if (!mlir::isa<BindingEquationOp>(op)) {
      for (mlir::Region &region : op.getRegions()) {
        regions.push_back(&region);
      }
    }
  }

  mlir::parallelForEach(&getContext(), regions,
                        [&](mlir::Region *region) { propagate(*region); });

  return mlir::success();
}

namespace mlir::bmodelica {
std::unique_ptr<mlir::Pass> createReadOnlyVariablesPropagationPass() {
  return std::make_unique<ReadOnlyVariablesPropagationPass>();
}

std::unique_ptr<mlir::Pass> createReadOnlyVariablesPropagationPass(
    const ReadOnlyVariablesPropagationPassOptions &options) {
  return std::make_unique<ReadOnlyVariablesPropagationPass>(options);
}
} // namespace mlir::bmodelica
