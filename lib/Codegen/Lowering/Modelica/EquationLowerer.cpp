#include "marco/Codegen/Lowering/Modelica/EquationLowerer.h"

using namespace ::marco;
using namespace ::marco::ast::modelica;
using namespace ::marco::codegen::lowering::modelica;
using namespace ::mlir::modelica;

namespace marco::codegen::lowering::modelica {
EquationLowerer::EquationLowerer(BridgeInterface *bridge) : Lowerer(bridge) {}

mlir::LogicalResult EquationLowerer::lower(const Equation &equation) {
  if (auto equality = equation.dyn_cast<EqualityEquation>()) {
    return lower(*equality);
  }

  if (auto callEquation = equation.dyn_cast<CallEquation>()) {
    return lower(*callEquation);
  }

  if (auto connect = equation.dyn_cast<ConnectEquation>()) {
    return lower(*connect);
  }

  if (auto ifEquation = equation.dyn_cast<IfEquation>()) {
    return lower(*ifEquation);
  }

  if (auto whenEquation = equation.dyn_cast<WhenEquation>()) {
    return lower(*whenEquation);
  }

  if (auto forEquation = equation.dyn_cast<ForEquation>()) {
    return lower(*forEquation);
  }

  return emitError(loc(equation), "unexpected equation");
}
} // namespace marco::codegen::lowering::modelica
