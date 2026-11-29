#include "marco/Codegen/Lowering/Modelica/ArrayConstructorLowerer.h"

using namespace ::marco;
using namespace ::marco::ast::modelica;
using namespace ::marco::codegen::lowering::modelica;
using namespace ::mlir::modelica;

namespace marco::codegen::lowering::modelica {
ArrayConstructorLowerer::ArrayConstructorLowerer(BridgeInterface *bridge)
    : Lowerer(bridge) {}

mlir::FailureOr<mlir::Value>
ArrayConstructorLowerer::lower(const ArrayConstructor &constructor) {
  mlir::Location location = loc(constructor);

  if (!constructor.getIterators().empty()) {
    Call call(constructor.getLocation());
    auto callee =
        std::make_unique<ComponentReference>(constructor.getLocation());
    callee->addPart({"array", {}, constructor.getLocation()});
    call.setCallee(std::move(callee));

    call.addArgument(std::unique_ptr<Expression>(static_cast<Expression *>(
        constructor.getElements()[0]->clone().release())));

    for (const Child<ForIndex> &iterator : constructor.getIterators()) {
      call.addIterator(std::unique_ptr<ForIndex>(
          static_cast<ForIndex *>(iterator->clone().release())));
    }

    // The array constructor with iterators is the same as the array
    // function with iterators.
    call.setParentOfChildren();
    return lowerArrayFor(call);
  }

  llvm::SmallVector<mlir::Value> elements;

  for (const Child<Expression> &element : constructor.getElements()) {
    auto value = lowerExpression(*element);

    if (mlir::failed(value)) {
      return mlir::failure();
    }

    elements.push_back(*value);
  }

  return createInferred<ArrayOp>(location, elements);
}
} // namespace marco::codegen::lowering::modelica
