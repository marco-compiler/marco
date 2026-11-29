#include "marco/Dialect/BaseModelica/Transforms/ReductionOpInterfaceImpl.h"
#include "marco/Dialect/BaseModelica/IR/Dialect.h"

using namespace ::mlir::bmodelica;

namespace {
/// The reduction of a tensor through a binary operation.
template <typename Op, typename CombiningOp>
struct BinaryReductionOpModel
    : public ::mlir::bmodelica::ReductionOpInterface::ExternalModel<
          BinaryReductionOpModel<Op, CombiningOp>, Op> {
  mlir::Value getReducedTensor(mlir::Operation *op) const {
    return mlir::cast<Op>(op).getTensor();
  }

  mlir::Value reduce(mlir::Operation *op, mlir::OpBuilder &builder,
                     mlir::Location loc, mlir::Value tensor) const {
    return builder.create<Op>(loc, op->getResult(0).getType(), tensor);
  }

  mlir::Value combine(mlir::Operation *op, mlir::OpBuilder &builder,
                      mlir::Location loc, mlir::Value lhs,
                      mlir::Value rhs) const {
    return builder.create<CombiningOp>(loc, op->getResult(0).getType(), lhs,
                                       rhs);
  }
};
} // namespace

namespace mlir::bmodelica {
void registerReductionOpInterfaceExternalModels(
    mlir::DialectRegistry &registry) {
  registry.addExtension(+[](mlir::MLIRContext *context,
                            BaseModelicaDialect *dialect) {
    ProductOp::attachInterface<::BinaryReductionOpModel<ProductOp, MulOp>>(
        *context);

    SumOp::attachInterface<::BinaryReductionOpModel<SumOp, AddOp>>(*context);
  });
}
} // namespace mlir::bmodelica
