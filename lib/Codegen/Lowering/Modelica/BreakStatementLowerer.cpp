#include "marco/Codegen/Lowering/Modelica/BreakStatementLowerer.h"

using namespace ::marco;
using namespace ::marco::ast::modelica;
using namespace ::marco::codegen::lowering::modelica;
using namespace ::mlir::modelica;

namespace marco::codegen::lowering::modelica {
BreakStatementLowerer::BreakStatementLowerer(BridgeInterface *bridge)
    : Lowerer(bridge) {}

mlir::LogicalResult
BreakStatementLowerer::lower(const BreakStatement &statement) {
  builder().create<BreakOp>(loc(statement));
  return mlir::success();
}
} // namespace marco::codegen::lowering::modelica
