#include "marco/Codegen/Lowering/Modelica/AlgorithmSectionLowerer.h"

using namespace ::marco;
using namespace ::marco::ast::modelica;
using namespace ::marco::codegen::lowering::modelica;
using namespace ::mlir::modelica;

namespace marco::codegen::lowering::modelica {
AlgorithmSectionLowerer::AlgorithmSectionLowerer(BridgeInterface *bridge)
    : Lowerer(bridge) {}

mlir::LogicalResult
AlgorithmSectionLowerer::lower(const AlgorithmSection &section) {
  auto op = createOp<AlgorithmSectionOp>(loc(section), 1);
  op.setInitial(section.isInitial());

  mlir::OpBuilder::InsertionGuard guard(builder());
  builder().setInsertionPointToStart(&op.getBodyRegion().emplaceBlock());
  bool failed = false;

  // The statements whose lowering fails are reported and omitted.
  for (const Child<Statement> &statement : section.getStatements()) {
    failed |= mlir::failed(lower(*statement));
  }

  return mlir::failure(failed);
}
} // namespace marco::codegen::lowering::modelica
