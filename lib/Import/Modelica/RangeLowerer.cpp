#include "marco/Import/Modelica/RangeLowerer.h"

using namespace ::marco;
using namespace ::marco::ast::modelica;
using namespace ::marco::import::modelica;
using namespace ::mlir::modelica;

namespace marco::import::modelica {
RangeLowerer::RangeLowerer(BridgeInterface *bridge) : Lowerer(bridge) {}

mlir::FailureOr<mlir::Value> RangeLowerer::lower(const Range &range) {
  mlir::Location location = loc(range);

  // A zero step would make the iteration endless.
  if (const Expression *step = range.getStep()) {
    auto integer = step->dyn_cast<IntegerLiteral>();
    auto real = step->dyn_cast<RealLiteral>();

    if ((integer && integer->getValue() == 0) ||
        (real && real->getValue() == 0)) {
      return emitError(loc(*step), "the step of a range can't be zero");
    }
  }

  llvm::SmallVector<mlir::Value, 3> operands;

  for (const Expression *operand :
       {range.getStart(), range.getStop(), range.getStep()}) {
    if (!operand) {
      continue;
    }

    auto value = lowerExpression(*operand);

    if (mlir::failed(value)) {
      return mlir::failure();
    }

    operands.push_back(*value);
  }

  return createInferred<RangeOp>(location, operands);
}
} // namespace marco::import::modelica
