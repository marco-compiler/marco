#include "marco/Import/BaseModelica/AlgorithmLowerer.h"

using namespace ::marco;
using namespace ::marco::import;
using namespace ::mlir::bmodelica;

namespace marco::import::bmodelica {
AlgorithmLowerer::AlgorithmLowerer(BridgeInterface *bridge) : Lowerer(bridge) {}

bool AlgorithmLowerer::lower(const ast::bmodelica::Algorithm &algorithm) {
  if (algorithm.empty()) {
    return true;
  }

  mlir::Location location = loc(algorithm.getLocation());

  auto algorithmOp = builder().create<AlgorithmOp>(location);
  assert(algorithmOp.getBodyRegion().empty());

  mlir::Block *algorithmBody =
      builder().createBlock(&algorithmOp.getBodyRegion());

  builder().setInsertionPointToStart(algorithmBody);

  for (size_t i = 0, e = algorithm.size(); i < e; ++i) {
    if (!lower(*algorithm[i])) {
      return false;
    }
  }

  eraseUnreachableOps(*algorithmBody);
  builder().setInsertionPointAfter(algorithmOp);
  return true;
}
} // namespace marco::import::bmodelica
