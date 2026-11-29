#include "marco/Dialect/Modelica/Transforms/ConversionPreparation.h"
#include "marco/Dialect/Modelica/IR/Dialect.h"
#include "mlir/IR/TypeUtilities.h"
#include "llvm/ADT/StringSet.h"

namespace mlir::modelica {
#define GEN_PASS_DEF_CONVERSIONPREPARATIONPASS
#include "marco/Dialect/Modelica/Transforms/Passes.h.inc"
} // namespace mlir::modelica

using namespace ::mlir::modelica;

namespace {
class ConversionPreparationPass
    : public mlir::modelica::impl::ConversionPreparationPassBase<
          ConversionPreparationPass> {
public:
  using ConversionPreparationPassBase<
      ConversionPreparationPass>::ConversionPreparationPassBase;

  void runOnOperation() override;

private:
  /// Remove the assertions within the equations of a model.
  void removeEquationAssertions(ModelOp modelOp);

  /// Collect the functions called by the models, directly or indirectly.
  llvm::StringSet<> collectCalledFunctions();

  /// Collect the names of the symbols referenced by an operation and by the
  /// nested ones.
  static void collectReferencedSymbols(mlir::Operation *op,
                                       llvm::SmallVectorImpl<llvm::StringRef> &names);
};
} // namespace

void ConversionPreparationPass::runOnOperation() {
  mlir::ModuleOp moduleOp = getOperation();

  for (ModelOp modelOp : moduleOp.getOps<ModelOp>()) {
    removeEquationAssertions(modelOp);
  }

  llvm::StringSet<> calledFunctions = collectCalledFunctions();

  for (mlir::Operation &op : llvm::make_early_inc_range(moduleOp.getOps())) {
    if (!mlir::isa<ModelicaDialect>(op.getDialect()) || mlir::isa<ModelOp>(op)) {
      continue;
    }

    if (auto functionOp = mlir::dyn_cast<FunctionOp>(op);
        functionOp && calledFunctions.contains(functionOp.getSymName())) {
      continue;
    }

    if (auto recordOp = mlir::dyn_cast<RecordOp>(op);
        recordOp && recordOp.getConstructor()) {
      continue;
    }

    op.erase();
  }
}

void ConversionPreparationPass::removeEquationAssertions(ModelOp modelOp) {
  llvm::SmallVector<AssertOp> assertOps;

  modelOp.walk([&](AssertOp assertOp) {
    if (mlir::isa<EquationSectionOp, ForEquationOp, IfEquationOp>(
            assertOp->getParentOp())) {
      assertOps.push_back(assertOp);
    }
  });

  for (AssertOp assertOp : assertOps) {
    mlir::emitWarning(assertOp.getLoc())
        << "assertions within equations are not supported, and are ignored";

    assertOp.erase();
  }
}

llvm::StringSet<> ConversionPreparationPass::collectCalledFunctions() {
  mlir::ModuleOp moduleOp = getOperation();
  llvm::StringMap<FunctionOp> functions;

  for (FunctionOp functionOp : moduleOp.getOps<FunctionOp>()) {
    functions[functionOp.getSymName()] = functionOp;
  }

  llvm::SmallVector<llvm::StringRef> worklist;

  for (ModelOp modelOp : moduleOp.getOps<ModelOp>()) {
    for (mlir::Operation &op : modelOp.getBody()->getOperations()) {
      // The String variables of the models are not converted, and thus
      // neither are the functions called by their modifications.
      if (auto variableOp = mlir::dyn_cast<VariableOp>(op);
          variableOp && mlir::isa<StringType>(
                            mlir::getElementTypeOrSelf(variableOp.getType()))) {
        continue;
      }

      collectReferencedSymbols(&op, worklist);
    }
  }

  llvm::StringSet<> calledFunctions;

  while (!worklist.empty()) {
    llvm::StringRef name = worklist.pop_back_val();
    FunctionOp functionOp = functions.lookup(name);

    if (functionOp && calledFunctions.insert(name).second) {
      collectReferencedSymbols(functionOp, worklist);
    }
  }

  return calledFunctions;
}

void ConversionPreparationPass::collectReferencedSymbols(
    mlir::Operation *op, llvm::SmallVectorImpl<llvm::StringRef> &names) {
  op->walk([&](mlir::Operation *nestedOp) {
    nestedOp->getAttrDictionary().walk([&](mlir::SymbolRefAttr symbolRef) {
      names.push_back(symbolRef.getRootReference().getValue());
    });
  });
}
