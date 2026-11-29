#include "marco/Codegen/Lowering/BaseModelica/ForEquationLowerer.h"

using namespace ::marco;
using namespace ::marco::codegen;
using namespace ::mlir::bmodelica;

namespace marco::codegen::lowering::bmodelica {
ForEquationLowerer::ForEquationLowerer(BridgeInterface *bridge)
    : Lowerer(bridge) {}

bool ForEquationLowerer::lower(const ast::bmodelica::ForEquation &forEquation) {
  ScopedSymbolTable::Scope scope(getScopedSymbolTable());
  mlir::Location location = loc(forEquation.getLocation());

  // We need to keep track of the first loop in order to restore
  // the insertion point right after that when we have finished
  // lowering all the nested inductions.
  mlir::Operation *firstOp = nullptr;

  llvm::SmallVector<mlir::Value, 3> inductions;

  for (size_t i = 0, e = forEquation.getNumOfForIndices(); i < e; ++i) {
    const ast::bmodelica::ForIndex *forIndex = forEquation.getForIndex(i);
    std::optional<LiteralRange> range = getLiteralRange(*forIndex);

    if (!range) {
      return false;
    }

    auto forEquationOp = builder().create<ForEquationOp>(
        location, range->begin, range->end, range->step);

    builder().setInsertionPointToStart(forEquationOp.getBody());

    // Add the induction variable to the symbol table
    insertVariable(forIndex->getName(),
                   Reference::ssa(builder(), forEquationOp.getInduction()));

    if (firstOp == nullptr) {
      firstOp = forEquationOp.getOperation();
    }
  }

  // Create the equation body.
  for (size_t i = 0, e = forEquation.getNumOfEquations(); i < e; ++i) {
    if (!lower(*forEquation.getEquation(i))) {
      return false;
    }
  }

  builder().setInsertionPointAfter(firstOp);

  return true;
}
} // namespace marco::codegen::lowering::bmodelica
