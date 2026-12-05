#include "marco/Import/BaseModelica/BreakStatementLowerer.h"

using namespace ::marco;
using namespace ::marco::import;
using namespace ::mlir::bmodelica;

namespace marco::import::bmodelica {
BreakStatementLowerer::BreakStatementLowerer(BridgeInterface *bridge)
    : Lowerer(bridge) {}

bool BreakStatementLowerer::lower(
    const ast::bmodelica::BreakStatement &statement) {
  mlir::Location location = loc(statement.getLocation());
  builder().create<BreakOp>(location);
  return true;
}
} // namespace marco::import::bmodelica
