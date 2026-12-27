#include "marco/Dialect/Modelica/Transforms/IfEquationToExpression.h"
#include "marco/Dialect/Modelica/IR/Dialect.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/IRMapping.h"

namespace mlir::modelica {
#define GEN_PASS_DEF_IFEQUATIONTOEXPRESSIONPASS
#include "marco/Dialect/Modelica/Transforms/Passes.h.inc"
} // namespace mlir::modelica

using namespace ::mlir::modelica;

namespace {
class IfEquationMerger {
public:
  explicit IfEquationMerger(ModelOp modelOp);

  mlir::LogicalResult run();

private:
  /// Replace an if-equation, whose branches contain only equations, with the
  /// merged equations.
  mlir::LogicalResult merge(IfEquationOp op);

  /// Collect the equations of a branch of an if-equation, reporting the
  /// operations that are not equations.
  mlir::LogicalResult
  collectEquations(mlir::Region &branch,
                   llvm::SmallVectorImpl<EquationOp> &equations);

  /// Create the equation whose sides select the sides of the given equations
  /// according to the condition of the if-equation.
  void createMergedEquation(mlir::OpBuilder &builder, IfEquationOp op,
                            EquationOp thenEquation, EquationOp elseEquation);

  /// Get the type of the if-expression selecting between values of the given
  /// types.
  static mlir::Type getMostGenericType(mlir::Type first, mlir::Type second);

private:
  ModelOp modelOp;
};
} // namespace

IfEquationMerger::IfEquationMerger(ModelOp modelOp) : modelOp(modelOp) {}

mlir::LogicalResult IfEquationMerger::run() {
  // The nested if-equations are visited before the enclosing ones, so that
  // the branches contain only equations once the enclosing ones are merged.
  llvm::SmallVector<IfEquationOp> ifOps;

  for (auto sectionOp : modelOp.getBody()->getOps<EquationSectionOp>()) {
    sectionOp.walk<mlir::WalkOrder::PostOrder>(
        [&](IfEquationOp ifOp) { ifOps.push_back(ifOp); });
  }

  for (IfEquationOp ifOp : ifOps) {
    if (mlir::failed(merge(ifOp))) {
      return mlir::failure();
    }
  }

  return mlir::success();
}

mlir::LogicalResult IfEquationMerger::merge(IfEquationOp op) {
  llvm::SmallVector<EquationOp> thenEquations;
  llvm::SmallVector<EquationOp> elseEquations;

  if (mlir::failed(collectEquations(op.getThenRegion(), thenEquations)) ||
      mlir::failed(collectEquations(op.getElseRegion(), elseEquations))) {
    return mlir::failure();
  }

  // The branches must have the same number of equations,
  // which are merged pairwise.
  if (thenEquations.size() != elseEquations.size()) {
    return mlir::emitError(op.getLoc())
           << "the branches of an if-equation whose condition is not known at "
              "compile time must have the same number of equations";
  }

  for (auto [thenEquation, elseEquation] :
       llvm::zip_equal(thenEquations, elseEquations)) {
    auto thenSides = mlir::cast<EquationSidesOp>(
        thenEquation.getBodyRegion().front().getTerminator());

    auto elseSides = mlir::cast<EquationSidesOp>(
        elseEquation.getBodyRegion().front().getTerminator());

    if (thenSides.getLhsValues().size() != elseSides.getLhsValues().size() ||
        thenSides.getRhsValues().size() != elseSides.getRhsValues().size()) {
      return mlir::emitError(op.getLoc())
             << "the equations of the branches of the "
                "if-equation have different numbers of values";
    }
  }

  mlir::OpBuilder builder(op);

  for (auto [thenEquation, elseEquation] :
       llvm::zip_equal(thenEquations, elseEquations)) {
    createMergedEquation(builder, op, thenEquation, elseEquation);
  }

  op.erase();
  return mlir::success();
}

mlir::LogicalResult IfEquationMerger::collectEquations(
    mlir::Region &branch, llvm::SmallVectorImpl<EquationOp> &equations) {
  if (branch.empty()) {
    return mlir::success();
  }

  for (mlir::Operation &op : branch.front().getOperations()) {
    if (auto equationOp = mlir::dyn_cast<EquationOp>(op)) {
      equations.push_back(equationOp);
      continue;
    }

    if (mlir::isa<ForEquationOp>(op)) {
      return mlir::emitError(op.getLoc())
             << "for-equations within if-equations whose condition is not "
                "known at compile time are not supported";
    }

    if (mlir::isa<WhenEquationOp>(op)) {
      return mlir::emitError(op.getLoc())
             << "when-equations are not supported yet";
    }

    return mlir::emitError(op.getLoc())
           << "'" << op.getName()
           << "' is not supported within if-equations whose "
              "condition is not known at compile time";
  }

  return mlir::success();
}

void IfEquationMerger::createMergedEquation(mlir::OpBuilder &builder,
                                            IfEquationOp op,
                                            EquationOp thenEquation,
                                            EquationOp elseEquation) {
  mlir::Location loc = op.getLoc();
  auto equationOp = builder.create<EquationOp>(loc);

  mlir::OpBuilder::InsertionGuard guard(builder);
  builder.setInsertionPointToStart(
      builder.createBlock(&equationOp.getBodyRegion()));

  // The condition and the values of both the branches are computed within
  // the merged equation.
  mlir::IRMapping mapping;

  auto cloneBody = [&](mlir::Region &region) -> mlir::Operation * {
    mlir::Block &block = region.front();

    // The sides of the equations are created anew.
    for (mlir::Operation &nestedOp : block.without_terminator()) {
      if (!mlir::isa<EquationSideOp>(nestedOp)) {
        builder.clone(nestedOp, mapping);
      }
    }

    return block.getTerminator();
  };

  mlir::Value condition = mapping.lookupOrDefault(
      cloneBody(op.getConditionRegion())->getOperand(0));

  auto thenSides =
      mlir::cast<EquationSidesOp>(cloneBody(thenEquation.getBodyRegion()));

  auto elseSides =
      mlir::cast<EquationSidesOp>(cloneBody(elseEquation.getBodyRegion()));

  auto select = [&](mlir::ValueRange thenValues, mlir::ValueRange elseValues,
                    llvm::SmallVectorImpl<mlir::Value> &result) {
    for (auto [thenValue, elseValue] :
         llvm::zip_equal(thenValues, elseValues)) {
      mlir::Value mappedThen = mapping.lookupOrDefault(thenValue);
      mlir::Value mappedElse = mapping.lookupOrDefault(elseValue);

      mlir::Type type =
          getMostGenericType(mappedThen.getType(), mappedElse.getType());

      auto ifExprOp = builder.create<IfExprOp>(loc, type, condition);

      mlir::OpBuilder::InsertionGuard ifGuard(builder);

      builder.createBlock(&ifExprOp.getThenRegion());
      builder.create<YieldOp>(loc, mappedThen);

      builder.createBlock(&ifExprOp.getElseRegion());
      builder.create<YieldOp>(loc, mappedElse);

      result.push_back(ifExprOp.getResult());
    }
  };

  llvm::SmallVector<mlir::Value> lhs;
  llvm::SmallVector<mlir::Value> rhs;
  select(thenSides.getLhsValues(), elseSides.getLhsValues(), lhs);
  select(thenSides.getRhsValues(), elseSides.getRhsValues(), rhs);

  mlir::Value lhsSide = builder.create<EquationSideOp>(loc, lhs);
  mlir::Value rhsSide = builder.create<EquationSideOp>(loc, rhs);
  builder.create<EquationSidesOp>(loc, lhsSide, rhsSide);
}

mlir::Type IfEquationMerger::getMostGenericType(mlir::Type first,
                                                mlir::Type second) {
  if (first == second) {
    return first;
  }

  auto firstTensor = mlir::dyn_cast<mlir::RankedTensorType>(first);
  auto secondTensor = mlir::dyn_cast<mlir::RankedTensorType>(second);

  if (firstTensor && secondTensor) {
    mlir::Type elementType = getMostGenericType(firstTensor.getElementType(),
                                                secondTensor.getElementType());

    return firstTensor.clone(elementType);
  }

  if (mlir::isa<RealType>(first) || mlir::isa<RealType>(second)) {
    return RealType::get(first.getContext());
  }

  if (mlir::isa<IntegerType>(first) || mlir::isa<IntegerType>(second)) {
    return IntegerType::get(first.getContext());
  }

  return first;
}

//===---------------------------------------------------------------------===//
// Pass
//===---------------------------------------------------------------------===//

namespace {
class IfEquationToExpressionPass
    : public mlir::modelica::impl::IfEquationToExpressionPassBase<
          IfEquationToExpressionPass> {
public:
  using IfEquationToExpressionPassBase<
      IfEquationToExpressionPass>::IfEquationToExpressionPassBase;

  void runOnOperation() override;
};
} // namespace

void IfEquationToExpressionPass::runOnOperation() {
  for (ModelOp modelOp : getOperation().getOps<ModelOp>()) {
    if (mlir::failed(IfEquationMerger(modelOp).run())) {
      return signalPassFailure();
    }
  }
}
