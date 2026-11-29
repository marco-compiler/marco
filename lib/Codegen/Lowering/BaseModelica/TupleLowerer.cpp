#include "marco/Codegen/Lowering/BaseModelica/TupleLowerer.h"

using namespace ::marco;
using namespace ::marco::codegen;
using namespace ::mlir::bmodelica;

namespace marco::codegen::lowering::bmodelica {
TupleLowerer::TupleLowerer(BridgeInterface *bridge) : Lowerer(bridge) {}

std::optional<Results> TupleLowerer::lower(const ast::bmodelica::Tuple &tuple) {
  Results result;

  for (size_t i = 0, e = tuple.size(); i < e; ++i) {
    auto values = lower(*tuple.getExpression(i));
    if (!values) {
      return std::nullopt;
    }

    // The only way to have multiple returns is to call a function, but
    // this is forbidden in a tuple declaration. In fact, a tuple is just
    // a container of references.
    if (values->size() != 1) {
      mlir::emitError(loc(tuple.getExpression(i)->getLocation()))
          << "the elements of a tuple must have a single value, but this has "
          << values->size();

      return std::nullopt;
    }

    result.append((*values)[0]);
  }

  return result;
}
} // namespace marco::codegen::lowering::bmodelica
