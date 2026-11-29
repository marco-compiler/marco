#include "marco/Codegen/Lowering/Modelica/ArrayConcatenationLowerer.h"

using namespace ::marco;
using namespace ::marco::ast::modelica;
using namespace ::marco::codegen::lowering::modelica;
using namespace ::mlir::modelica;

namespace marco::codegen::lowering::modelica {
ArrayConcatenationLowerer::ArrayConcatenationLowerer(BridgeInterface *bridge)
    : Lowerer(bridge) {}

mlir::FailureOr<mlir::Value>
ArrayConcatenationLowerer::lower(const ArrayConcatenation &concatenation) {
  mlir::Location location = loc(concatenation);
  mlir::MLIRContext *context = builder().getContext();

  // [A, B; C, D] is cat(1, cat(2, A, B), cat(2, C, D)), with the arrays
  // promoted to at least two dimensions.
  auto promote = [&](mlir::Value value,
                     int64_t rank) -> mlir::FailureOr<mlir::Value> {
    llvm::SmallVector<int64_t> shape(getShape(value.getType()));

    if (static_cast<int64_t>(shape.size()) >= rank) {
      return value;
    }

    shape.resize(rank, 1);

    mlir::Type type =
        getValueType(shape, mlir::getElementTypeOrSelf(value.getType()));

    return builder()
        .create<PromoteOp>(location, type, value,
                           builder().getI64IntegerAttr(rank))
        .getResult();
  };

  auto concatenate = [&](llvm::ArrayRef<mlir::Value> values,
                         int64_t dimension) -> mlir::FailureOr<mlir::Value> {
    int64_t rank = 2;

    for (mlir::Value value : values) {
      rank = std::max<int64_t>(rank, getShape(value.getType()).size());
    }

    // The dimension is zero-based in the dialect.
    llvm::SmallVector<mlir::Value> operands;
    operands.push_back(builder().create<ConstantOp>(
        location, mlir::modelica::IntegerAttr::get(context, dimension - 1)));

    for (mlir::Value value : values) {
      auto promoted = promote(value, rank);

      if (mlir::failed(promoted)) {
        return mlir::failure();
      }

      operands.push_back(*promoted);
    }

    if (operands.size() == 2) {
      return operands[1];
    }

    return createInferred<CatOp>(location, operands);
  };

  llvm::SmallVector<mlir::Value> rows;

  for (size_t i = 0, e = concatenation.getNumRows(); i < e; ++i) {
    llvm::SmallVector<mlir::Value> elements;

    for (const Child<Expression> &element : concatenation.getRow(i)) {
      auto value = lowerExpression(*element);

      if (mlir::failed(value)) {
        return mlir::failure();
      }

      elements.push_back(*value);
    }

    auto rowValue = concatenate(elements, 2);

    if (mlir::failed(rowValue)) {
      return mlir::failure();
    }

    rows.push_back(*rowValue);
  }

  return concatenate(rows, 1);
}
} // namespace marco::codegen::lowering::modelica
