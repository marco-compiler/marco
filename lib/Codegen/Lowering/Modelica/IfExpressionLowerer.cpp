#include "marco/Codegen/Lowering/Modelica/IfExpressionLowerer.h"

using namespace ::marco;
using namespace ::marco::ast::modelica;
using namespace ::marco::codegen::lowering::modelica;
using namespace ::mlir::modelica;

namespace marco::codegen::lowering::modelica {
IfExpressionLowerer::IfExpressionLowerer(BridgeInterface *bridge)
    : Lowerer(bridge) {}

mlir::FailureOr<mlir::Value>
IfExpressionLowerer::lower(const IfExpression &ifExpression) {
  mlir::Location location = loc(ifExpression);

  // Lower the branches from the last one, nesting each of them into the
  // else region of the previous one.
  std::function<mlir::FailureOr<mlir::Value>(size_t)> lowerBranch =
      [&](size_t index) -> mlir::FailureOr<mlir::Value> {
    auto condition = lowerExpression(*ifExpression.getConditions()[index]);

    if (mlir::failed(condition)) {
      return mlir::failure();
    }

    // The result type is set once the branches are lowered.
    auto op = builder().create<IfExprOp>(location, builder().getNoneType(),
                                         *condition);

    auto lowerRegion = [&](mlir::Region &region,
                           auto lowerValue) -> mlir::FailureOr<mlir::Type> {
      mlir::OpBuilder::InsertionGuard guard(builder());
      builder().setInsertionPointToStart(&region.emplaceBlock());
      mlir::FailureOr<mlir::Value> value = lowerValue();

      if (mlir::failed(value)) {
        return mlir::failure();
      }

      builder().create<YieldOp>(location, *value);
      return value->getType();
    };

    auto thenType = lowerRegion(op.getThenRegion(), [&]() {
      return lowerExpression(*ifExpression.getValues()[index]);
    });

    auto elseType = lowerRegion(op.getElseRegion(), [&]() {
      if (index + 1 < ifExpression.getConditions().size()) {
        return lowerBranch(index + 1);
      }

      return lowerExpression(*ifExpression.getElseValue());
    });

    if (mlir::failed(thenType) || mlir::failed(elseType)) {
      op.erase();
      return mlir::failure();
    }

    mlir::Type resultType = combineTypes(*thenType, *elseType);

    if (!resultType) {
      op.erase();
      return emitError(location, "the branches of the if-expression have "
                                 "incompatible types");
    }

    op.getResult().setType(resultType);
    return op.getResult();
  };

  return lowerBranch(0);
}

mlir::Type IfExpressionLowerer::combineTypes(mlir::Type lhs, mlir::Type rhs) {
  if (isCoercibleTo(lhs, rhs)) {
    return rhs;
  }

  if (isCoercibleTo(rhs, lhs)) {
    return lhs;
  }

  // Arrays with different sizes are allowed if the condition is evaluable,
  // in which case the size is known only after its evaluation.
  llvm::ArrayRef<int64_t> lhsShape = getShape(lhs);
  llvm::ArrayRef<int64_t> rhsShape = getShape(rhs);

  if (lhsShape.empty() || lhsShape.size() != rhsShape.size()) {
    return nullptr;
  }

  llvm::SmallVector<int64_t> shape;

  for (auto [lhsDim, rhsDim] : llvm::zip(lhsShape, rhsShape)) {
    shape.push_back(lhsDim == rhsDim ? lhsDim : mlir::ShapedType::kDynamic);
  }

  mlir::Type lhsType = getValueType(shape, mlir::getElementTypeOrSelf(lhs));
  mlir::Type rhsType = getValueType(shape, mlir::getElementTypeOrSelf(rhs));

  if (isCoercibleTo(lhsType, rhsType)) {
    return rhsType;
  }

  if (isCoercibleTo(rhsType, lhsType)) {
    return lhsType;
  }

  return nullptr;
}
} // namespace marco::codegen::lowering::modelica
