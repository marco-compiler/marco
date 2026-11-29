#include "marco/Codegen/Lowering/Modelica/EndLowerer.h"

using namespace ::marco;
using namespace ::marco::ast::modelica;
using namespace ::marco::codegen::lowering::modelica;
using namespace ::mlir::modelica;

namespace marco::codegen::lowering::modelica {
EndLowerer::EndLowerer(BridgeInterface *bridge) : Lowerer(bridge) {}

mlir::FailureOr<mlir::Value> EndLowerer::lower(const End &end) {
  mlir::Location location = loc(end);
  mlir::MLIRContext *context = builder().getContext();

  auto subscripted = getContext().getSubscriptedArray();

  if (!subscripted) {
    return emitError(location, "'end' used outside of array subscripts");
  }

  auto [array, dimension] = *subscripted;

  mlir::Value index = builder().create<ConstantOp>(
      location, mlir::modelica::IntegerAttr::get(
                    context, static_cast<int64_t>(dimension)));

  return createInferred<SizeOp>(location, {array, index});
}
} // namespace marco::codegen::lowering::modelica
