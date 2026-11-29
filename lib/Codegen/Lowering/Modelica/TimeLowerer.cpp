#include "marco/Codegen/Lowering/Modelica/TimeLowerer.h"

using namespace ::marco;
using namespace ::marco::ast::modelica;
using namespace ::marco::codegen::lowering::modelica;
using namespace ::mlir::modelica;

namespace marco::codegen::lowering::modelica {
TimeLowerer::TimeLowerer(BridgeInterface *bridge) : Lowerer(bridge) {}

mlir::FailureOr<mlir::Value> TimeLowerer::lower(const Time &time) {
  return createInferred<TimeOp>(loc(time), {});
}
} // namespace marco::codegen::lowering::modelica
