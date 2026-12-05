#include "marco/Import/BaseModelica/CallStatementLowerer.h"

using namespace ::marco;
using namespace ::marco::import;
using namespace ::mlir::bmodelica;

namespace marco::import::bmodelica {
CallStatementLowerer::CallStatementLowerer(BridgeInterface *bridge)
    : Lowerer(bridge) {}

bool CallStatementLowerer::lower(
    const ast::bmodelica::CallStatement &statement) {
  return static_cast<bool>(lower(*statement.getCall()));
}
} // namespace marco::import::bmodelica
