#include "marco/Dialect/BaseModelica/Transforms/FunctionUnwrap.h"
#include "marco/Dialect/BaseModelica/IR/Dialect.h"
#include "mlir/Transforms/DialectConversion.h"

namespace mlir::bmodelica {
#define GEN_PASS_DEF_FUNCTIONUNWRAPPASS
#include "marco/Dialect/BaseModelica/Transforms/Passes.h.inc"
} // namespace mlir::bmodelica

using namespace ::mlir::bmodelica;

using CallsMap = llvm::DenseMap<FunctionOp, llvm::SmallVector<CallOp>>;

/// The functions created by the unwrapping, indexed by the original ones.
using UnwrappedFunctionsMap = llvm::DenseMap<FunctionOp, FunctionOp>;

namespace {
/// The functions referenced by name in the attributes of a function.
struct FunctionReferences {
  FunctionOp functionOp;
  FunctionOp derivativeOp;
  llvm::SmallVector<std::pair<unsigned, FunctionOp>> inverseOps;
};

class FunctionUnwrapPass
    : public mlir::bmodelica::impl::FunctionUnwrapPassBase<FunctionUnwrapPass> {
public:
  using FunctionUnwrapPassBase<FunctionUnwrapPass>::FunctionUnwrapPassBase;

  void runOnOperation() override;

private:
  /// Collect the functions referenced by the derivative and inverse
  /// attributes.
  llvm::SmallVector<FunctionReferences>
  collectFunctionReferences(mlir::ModuleOp moduleOp);

  /// Update the derivative and inverse attributes with the new names of the
  /// referenced functions.
  void
  updateFunctionReferences(llvm::ArrayRef<FunctionReferences> references,
                           const UnwrappedFunctionsMap &unwrappedFunctions);
};
} // namespace

namespace {
class FunctionOpPattern : public mlir::OpRewritePattern<FunctionOp> {
public:
  FunctionOpPattern(mlir::MLIRContext *context,
                    mlir::SymbolTableCollection &symbolTableCollection,
                    const CallsMap &callsMap,
                    UnwrappedFunctionsMap &unwrappedFunctions)
      : mlir::OpRewritePattern<FunctionOp>(context),
        symbolTableCollection(&symbolTableCollection), callsMap(&callsMap),
        unwrappedFunctions(&unwrappedFunctions) {}

  mlir::LogicalResult
  matchAndRewrite(FunctionOp op,
                  mlir::PatternRewriter &rewriter) const override {
    auto moduleOp = op->getParentOfType<mlir::ModuleOp>();
    rewriter.setInsertionPointToEnd(moduleOp.getBody());

    // Compute the new name.
    llvm::SmallVector<std::string> namesStack;
    namesStack.push_back(op.getSymName().str());
    mlir::Operation *parentOp = op->getParentOp();

    while (parentOp && !mlir::isa<mlir::ModuleOp>(parentOp)) {
      if (auto classInterface = mlir::dyn_cast<ClassInterface>(parentOp)) {
        auto symbolInt =
            mlir::cast<mlir::SymbolOpInterface>(classInterface.getOperation());

        namesStack.push_back(symbolInt.getName().str());
      }

      parentOp = parentOp->getParentOp();
    }

    assert(!namesStack.empty());
    std::string newName = namesStack.back();

    for (size_t i = 1, e = namesStack.size(); i < e; ++i) {
      newName += "_" + namesStack[e - i - 1];
    }

    auto newFunctionOp = rewriter.create<FunctionOp>(op.getLoc(), newName);

    // Keep the attributes of the function (derivative, inverse, inlining,
    // etc.). The references to other functions are updated at the end.
    newFunctionOp->setAttrs(op->getAttrDictionary());
    newFunctionOp.setSymName(newName);

    rewriter.inlineRegionBefore(op.getBodyRegion(),
                                newFunctionOp.getBodyRegion(),
                                newFunctionOp.getBodyRegion().end());

    // Add the new function to the module and to the symbol table.
    // This ensures that no name clash happens.
    symbolTableCollection->getSymbolTable(moduleOp).insert(newFunctionOp);
    (*unwrappedFunctions)[op] = newFunctionOp;

    // Update the calls to the old function.
    for (CallOp callOp : getCallOps(op)) {
      rewriter.setInsertionPoint(callOp);

      rewriter.replaceOpWithNewOp<CallOp>(
          callOp, newFunctionOp, callOp.getArgs(), callOp.getArgNames());
    }

    // Erase the old function.
    mlir::Operation *oldParentSymbolTable =
        op->getParentWithTrait<mlir::OpTrait::SymbolTable>();

    if (oldParentSymbolTable) {
      auto &oldSymbolTable =
          symbolTableCollection->getSymbolTable(oldParentSymbolTable);

      oldSymbolTable.remove(op);
      symbolTableCollection->invalidateSymbolTable(op);
    }

    rewriter.eraseOp(op);
    return mlir::success();
  }

private:
  llvm::ArrayRef<CallOp> getCallOps(FunctionOp functionOp) const {
    auto it = callsMap->find(functionOp);

    if (it == callsMap->end()) {
      return {};
    }

    return it->getSecond();
  }

private:
  mlir::SymbolTableCollection *symbolTableCollection;
  const CallsMap *callsMap;
  UnwrappedFunctionsMap *unwrappedFunctions;
};
} // namespace

namespace {
/// Resolve a function name as seen from the given function, by searching it
/// first among its siblings and then in the enclosing scopes.
FunctionOp resolveFunction(FunctionOp functionOp, llvm::StringRef name) {
  for (mlir::Operation *scope = functionOp->getParentOp(); scope;
       scope = scope->getParentOp()) {
    if (!scope->hasTrait<mlir::OpTrait::SymbolTable>()) {
      continue;
    }

    if (auto resolved = mlir::dyn_cast_or_null<FunctionOp>(
            mlir::SymbolTable::lookupSymbolIn(scope, name))) {
      return resolved;
    }
  }

  return nullptr;
}
} // namespace

void FunctionUnwrapPass::runOnOperation() {
  auto moduleOp = getOperation();
  mlir::SymbolTableCollection symbolTableCollection;
  CallsMap callsMap;
  UnwrappedFunctionsMap unwrappedFunctions;

  llvm::SmallVector<FunctionReferences> functionReferences =
      collectFunctionReferences(moduleOp);

  moduleOp.walk([&](CallOp callOp) {
    mlir::Operation *callee =
        callOp.getFunction(moduleOp, symbolTableCollection);

    if (callee && mlir::isa<FunctionOp>(callee)) {
      auto functionOp = mlir::cast<FunctionOp>(callee);
      callsMap[functionOp].push_back(callOp);
    }
  });

  mlir::ConversionTarget target(getContext());

  target.addDynamicallyLegalOp<FunctionOp>([&](FunctionOp op) {
    return mlir::isa<mlir::ModuleOp>(op->getParentOp());
  });

  target.markUnknownOpDynamicallyLegal(
      [](mlir::Operation *op) { return true; });

  mlir::RewritePatternSet patterns(&getContext());

  patterns.insert<FunctionOpPattern>(&getContext(), symbolTableCollection,
                                     callsMap, unwrappedFunctions);

  if (mlir::failed(
          applyPartialConversion(moduleOp, target, std::move(patterns)))) {
    return signalPassFailure();
  }

  updateFunctionReferences(functionReferences, unwrappedFunctions);
}

llvm::SmallVector<FunctionReferences>
FunctionUnwrapPass::collectFunctionReferences(mlir::ModuleOp moduleOp) {
  llvm::SmallVector<FunctionReferences> result;

  moduleOp.walk([&](FunctionOp functionOp) {
    FunctionReferences references;
    references.functionOp = functionOp;

    if (auto derivative = functionOp.getDerivativeAttr()) {
      references.derivativeOp =
          resolveFunction(functionOp, derivative.getName());
    }

    if (auto inverse =
            functionOp->getAttrOfType<InverseFunctionsAttr>("inverse")) {
      for (unsigned argument : inverse.getInverseFunctionsMap()) {
        if (FunctionOp resolved =
                resolveFunction(functionOp, inverse.getFunction(argument))) {
          references.inverseOps.emplace_back(argument, resolved);
        }
      }
    }

    if (references.derivativeOp || !references.inverseOps.empty()) {
      result.push_back(std::move(references));
    }
  });

  return result;
}

void FunctionUnwrapPass::updateFunctionReferences(
    llvm::ArrayRef<FunctionReferences> references,
    const UnwrappedFunctionsMap &unwrappedFunctions) {
  mlir::MLIRContext *context = &getContext();

  // The original functions of the unwrapped ones have been erased, so they are
  // used only as keys.
  auto getCurrentFunction = [&](FunctionOp functionOp) {
    if (FunctionOp unwrapped = unwrappedFunctions.lookup(functionOp)) {
      return unwrapped;
    }

    return functionOp;
  };

  for (const FunctionReferences &reference : references) {
    FunctionOp functionOp = getCurrentFunction(reference.functionOp);

    if (reference.derivativeOp) {
      auto derivative = functionOp.getDerivativeAttr();
      FunctionOp derivativeOp = getCurrentFunction(reference.derivativeOp);

      functionOp.setDerivativeAttr(FunctionDerivativeAttr::get(
          context, derivativeOp.getSymName(), derivative.getOrder()));
    }

    if (!reference.inverseOps.empty()) {
      auto inverse = functionOp->getAttrOfType<InverseFunctionsAttr>("inverse");
      llvm::DenseMap<unsigned, llvm::StringRef> newNames;

      for (auto [argument, inverseOp] : reference.inverseOps) {
        newNames[argument] = getCurrentFunction(inverseOp).getSymName();
      }

      InverseFunctionsMap map;

      for (unsigned argument : inverse.getInverseFunctionsMap()) {
        llvm::StringRef name = newNames.lookup(argument);

        if (name.empty()) {
          name = inverse.getFunction(argument);
        }

        map[argument] =
            std::make_pair(name, inverse.getArgumentsIndexes(argument));
      }

      functionOp->setAttr("inverse", InverseFunctionsAttr::get(context, map));
    }
  }
}

namespace mlir::bmodelica {
std::unique_ptr<mlir::Pass> createFunctionUnwrapPass() {
  return std::make_unique<FunctionUnwrapPass>();
}
} // namespace mlir::bmodelica
