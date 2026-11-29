#include "marco/Codegen/Lowering/Modelica/RangeLowerer.h"

using namespace ::marco;
using namespace ::marco::ast::modelica;
using namespace ::marco::codegen::lowering::modelica;
using namespace ::mlir::modelica;

namespace marco::codegen::lowering::modelica {
RangeLowerer::RangeLowerer(BridgeInterface *bridge) : Lowerer(bridge) {}

mlir::FailureOr<mlir::Value> RangeLowerer::lower(const Range &range) {
  mlir::Location location = loc(range);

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
} // namespace marco::codegen::lowering::modelica
