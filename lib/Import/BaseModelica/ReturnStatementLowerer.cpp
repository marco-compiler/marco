#include "marco/Import/BaseModelica/ReturnStatementLowerer.h"

using namespace ::marco;
using namespace ::marco::import;
using namespace ::mlir::bmodelica;

namespace marco::import::bmodelica {
ReturnStatementLowerer::ReturnStatementLowerer(BridgeInterface *bridge)
    : Lowerer(bridge) {}

bool ReturnStatementLowerer::lower(
    const ast::bmodelica::ReturnStatement &statement) {
  mlir::Location location = loc(statement.getLocation());
  builder().create<ReturnOp>(location);
  return true;
}
} // namespace marco::import::bmodelica
