#include "marco/Dialect/BaseModelica/Transforms/Normalization.h"
#include "marco/Dialect/BaseModelica/IR/Dialect.h"
#include "marco/Dialect/BaseModelica/IR/Ops.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"

namespace mlir::bmodelica {
#define GEN_PASS_DEF_NORMALIZATIONPASS
#include "marco/Dialect/BaseModelica/Transforms/Passes.h.inc"
} // namespace mlir::bmodelica

using namespace ::mlir::bmodelica;

namespace {
class NormalizationPass
    : public mlir::bmodelica::impl::NormalizationPassBase<NormalizationPass> {
public:
  using NormalizationPassBase<NormalizationPass>::NormalizationPassBase;

  void runOnOperation() override {
    mlir::RewritePatternSet patterns(&getContext());
    populateNormalizationPatterns(patterns);

    // Only apply the requested patterns, without optimizing the code.
    mlir::GreedyRewriteConfig config;
    config.setMaxIterations(mlir::GreedyRewriteConfig::kNoLimit);
    config.enableFolding(false);
    config.enableConstantCSE(false);

    config.setRegionSimplificationLevel(
        mlir::GreedySimplifyRegionLevel::Disabled);

    if (mlir::failed(mlir::applyPatternsGreedily(
            getOperation(), std::move(patterns), config))) {
      return signalPassFailure();
    }
  }
};
} // namespace

namespace mlir::bmodelica {
std::unique_ptr<mlir::Pass> createNormalizationPass() {
  return std::make_unique<NormalizationPass>();
}
} // namespace mlir::bmodelica
