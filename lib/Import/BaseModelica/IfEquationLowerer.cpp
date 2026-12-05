#include "marco/Import/BaseModelica/IfEquationLowerer.h"

using namespace ::marco;
using namespace ::marco::import;
using namespace ::mlir::bmodelica;

namespace marco::import::bmodelica {
IfEquationLowerer::IfEquationLowerer(BridgeInterface *bridge)
    : Lowerer(bridge) {}

bool IfEquationLowerer::lower(const ast::bmodelica::IfEquation &equation) {
  mlir::emitError(loc(equation.getLocation()))
      << "if-equations are not supported yet";

  return false;
}
} // namespace marco::import::bmodelica
