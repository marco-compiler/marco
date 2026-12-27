#include "marco/Dialect/BaseModelica/Transforms/FunctionMangling.h"
#include "marco/Dialect/BaseModelica/IR/Dialect.h"

namespace mlir::bmodelica {
#define GEN_PASS_DEF_FUNCTIONMANGLINGPASS
#include "marco/Dialect/BaseModelica/Transforms/Passes.h.inc"
} // namespace mlir::bmodelica

using namespace ::mlir::bmodelica;

namespace {
class FunctionManglingPass
    : public mlir::bmodelica::impl::FunctionManglingPassBase<
          FunctionManglingPass> {
public:
  using FunctionManglingPassBase::FunctionManglingPassBase;

  void runOnOperation() override;
};

// The dot can't appear in the Modelica identifiers, nor in the names of the
// runtime library functions (whose prefix is "_M") or of the external C
// functions, so the mangled names can't collide with them.
std::string getMangled(llvm::StringRef name) { return "_M." + name.str(); }

mlir::SymbolRefAttr getMangled(mlir::SymbolRefAttr name) {
  return mlir::SymbolRefAttr::get(name.getContext(),
                                  getMangled(name.getRootReference()),
                                  name.getNestedReferences());
}
} // namespace

void FunctionManglingPass::runOnOperation() {
  getOperation().walk([](mlir::Operation *op) {
    if (auto callOp = mlir::dyn_cast<CallOp>(op)) {
      callOp.setCalleeAttr(getMangled(callOp.getCallee()));
      return;
    }

    if (auto functionOp = mlir::dyn_cast<FunctionOp>(op)) {
      mlir::MLIRContext *context = functionOp.getContext();

      functionOp.setSymNameAttr(
          mlir::StringAttr::get(context, getMangled(functionOp.getSymName())));

      // The derivatives and the inverses are referenced by name.
      if (auto derivative = functionOp.getDerivativeAttr()) {
        functionOp.setDerivativeAttr(FunctionDerivativeAttr::get(
            context, getMangled(derivative.getName()), derivative.getOrder()));
      }

      if (auto inverse =
              functionOp->getAttrOfType<InverseFunctionsAttr>("inverse")) {
        InverseFunctionsMap map;
        llvm::SmallVector<std::string> names;

        for (unsigned argument : inverse.getInverseFunctionsMap()) {
          names.push_back(getMangled(inverse.getFunction(argument)));
        }

        size_t index = 0;

        for (unsigned argument : inverse.getInverseFunctionsMap()) {
          map[argument] = std::make_pair(llvm::StringRef(names[index++]),
                                         inverse.getArgumentsIndexes(argument));
        }

        functionOp->setAttr("inverse", InverseFunctionsAttr::get(context, map));
      }
    }
  });
}

namespace mlir::bmodelica {
std::unique_ptr<mlir::Pass> createFunctionManglingPass() {
  return std::make_unique<FunctionManglingPass>();
}
} // namespace mlir::bmodelica
