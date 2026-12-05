#include "marco/Import/Modelica/EquationSectionLowerer.h"

using namespace ::marco;
using namespace ::marco::ast::modelica;
using namespace ::marco::import::modelica;
using namespace ::mlir::modelica;

namespace marco::import::modelica {
EquationSectionLowerer::EquationSectionLowerer(BridgeInterface *bridge)
    : Lowerer(bridge) {}

mlir::LogicalResult
EquationSectionLowerer::lower(const EquationSection &section) {
  auto op = createOp<EquationSectionOp>(loc(section), 1);
  op.setInitial(section.isInitial());

  mlir::OpBuilder::InsertionGuard guard(builder());
  builder().setInsertionPointToStart(&op.getBodyRegion().emplaceBlock());
  bool failed = false;

  // The equations whose lowering fails are reported and omitted.
  for (const Child<Equation> &equation : section.getEquations()) {
    failed |= mlir::failed(lower(*equation));
  }

  return mlir::failure(failed);
}
} // namespace marco::import::modelica
