#include "marco/Import/Modelica/ReturnStatementLowerer.h"

using namespace ::marco;
using namespace ::marco::ast::modelica;
using namespace ::marco::import::modelica;
using namespace ::mlir::modelica;

namespace marco::import::modelica {
ReturnStatementLowerer::ReturnStatementLowerer(BridgeInterface *bridge)
    : Lowerer(bridge) {}

mlir::LogicalResult
ReturnStatementLowerer::lower(const ReturnStatement &statement) {
  builder().create<ReturnOp>(loc(statement));
  return mlir::success();
}
} // namespace marco::import::modelica
