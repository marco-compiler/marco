#include "marco/Codegen/Lowering/Modelica/SubscriptedLowerer.h"

using namespace ::marco;
using namespace ::marco::ast::modelica;
using namespace ::marco::codegen::lowering::modelica;
using namespace ::mlir::modelica;

namespace marco::codegen::lowering::modelica {
SubscriptedLowerer::SubscriptedLowerer(BridgeInterface *bridge)
    : Lowerer(bridge) {}

mlir::FailureOr<mlir::Value>
SubscriptedLowerer::lower(const Subscripted &subscripted) {
  mlir::Location location = loc(subscripted);

  auto base = lowerExpression(*subscripted.getBase());

  if (mlir::failed(base)) {
    return mlir::failure();
  }

  return lowerSubscripts(*base, subscripted.getSubscripts(), location);
}

mlir::FailureOr<mlir::Value> SubscriptedLowerer::lowerSubscripts(
    mlir::Value array, ChildrenRef<Expression> subscripts,
    mlir::Location location, size_t leadingDims) {
  auto arrayType = mlir::dyn_cast<mlir::RankedTensorType>(array.getType());

  if (!arrayType || static_cast<int64_t>(leadingDims) == arrayType.getRank()) {
    return emitError(location, "subscripts applied to a scalar value");
  }

  if (static_cast<int64_t>(leadingDims + subscripts.size()) >
      arrayType.getRank()) {
    return emitError(location,
                     "too many subscripts for an array of rank " +
                         llvm::Twine(arrayType.getRank() - leadingDims));
  }

  llvm::SmallVector<mlir::Value> indices;
  llvm::SmallVector<bool> colons;
  llvm::SmallVector<int64_t> shape;

  // The dimensions selected entirely.
  for (size_t dimension = 0; dimension < leadingDims; ++dimension) {
    colons.push_back(true);
    shape.push_back(arrayType.getDimSize(dimension));
  }

  for (auto [position, subscript] : llvm::enumerate(subscripts)) {
    size_t dimension = leadingDims + position;

    if (subscript->isa<Colon>()) {
      colons.push_back(true);
      shape.push_back(arrayType.getDimSize(dimension));
      continue;
    }

    getContext().pushSubscriptedArray(array, dimension);
    auto index = lowerExpression(*subscript);
    getContext().popSubscriptedArray();

    if (mlir::failed(index)) {
      return mlir::failure();
    }

    index = toZeroBasedIndex(*index, location);

    if (mlir::failed(index)) {
      return mlir::failure();
    }

    colons.push_back(false);
    indices.push_back(*index);

    // Vector indices select multiple elements.
    if (auto indexType =
            mlir::dyn_cast<mlir::RankedTensorType>(index->getType())) {
      if (indexType.getRank() != 1) {
        return emitError(location, "array indices must be vectors");
      }

      shape.push_back(indexType.getDimSize(0));
    }
  }

  for (int64_t dimension = leadingDims + subscripts.size();
       dimension < arrayType.getRank(); ++dimension) {
    shape.push_back(arrayType.getDimSize(dimension));
  }

  mlir::Type type = getValueType(shape, arrayType.getElementType());

  return builder()
      .create<SubscriptOp>(location, type, array, indices,
                           builder().getDenseBoolArrayAttr(colons))
      .getResult();
}
} // namespace marco::codegen::lowering::modelica
