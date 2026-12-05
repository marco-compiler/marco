#include "marco/Import/Modelica/TimeLowerer.h"

using namespace ::marco;
using namespace ::marco::ast::modelica;
using namespace ::marco::import::modelica;
using namespace ::mlir::modelica;

namespace marco::import::modelica {
TimeLowerer::TimeLowerer(BridgeInterface *bridge) : Lowerer(bridge) {}

mlir::FailureOr<mlir::Value> TimeLowerer::lower(const Time &time) {
  return createInferred<TimeOp>(loc(time), {});
}
} // namespace marco::import::modelica
