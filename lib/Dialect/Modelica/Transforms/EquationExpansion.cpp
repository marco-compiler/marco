#include "marco/Dialect/Modelica/Transforms/EquationExpansion.h"
#include "marco/Dialect/Modelica/IR/Dialect.h"
#include "marco/Dialect/Modelica/Transforms/ExpressionInterpreter.h"
#include "marco/Dialect/Modelica/Transforms/ParameterEvaluator.h"
#include "mlir/IR/Builders.h"

namespace mlir::modelica {
#define GEN_PASS_DEF_EQUATIONEXPANSIONPASS
#include "marco/Dialect/Modelica/Transforms/Passes.h.inc"
} // namespace mlir::modelica

using namespace ::mlir::modelica;

namespace {
/// Arithmetic progression of integers, with the last value included.
struct Progression {
  int64_t from;
  int64_t to;
  int64_t step;
};

class EquationExpander {
public:
  explicit EquationExpander(ModelOp modelOp);

  mlir::LogicalResult run();

private:
  /// Expand the equations of a block. The for-equations are expanded only if
  /// requested, that is if they are not nested within if-equations whose
  /// condition can't be evaluated.
  mlir::LogicalResult expand(mlir::Block &block, bool expandForEquations);

  /// Expand a for-equation, returning the operation following the ones
  /// replacing it.
  mlir::FailureOr<mlir::Operation *> expandForEquation(ForEquationOp op);

  /// Expand an if-equation, returning the first operation to be visited
  /// next, that is the first one of the selected branch if the condition
  /// can be evaluated.
  mlir::FailureOr<mlir::Operation *> expandIfEquation(IfEquationOp op,
                                                      bool expandForEquations);

  /// Get whether the iteration range of a for-equation or the condition of
  /// an if-equation nested within the for-equation depend on its induction
  /// variable, in which case the for-equation has to be unrolled.
  static bool mustUnroll(ForEquationOp op);

  /// Replace a for-equation with a copy of its equations for each value of
  /// the induction variable. Returns the first of the copied operations, if
  /// any.
  mlir::Operation *unroll(ForEquationOp op,
                          llvm::ArrayRef<mlir::Attribute> values);

  /// Replace the iteration range of a for-equation with its value.
  void setRange(ForEquationOp op, mlir::TypedAttr values,
                const Progression &progression);

  static std::optional<Progression>
  getProgression(llvm::ArrayRef<mlir::Attribute> values);

private:
  ModelOp modelOp;
  ParameterEvaluator evaluator;
};
} // namespace

EquationExpander::EquationExpander(ModelOp modelOp)
    : modelOp(modelOp), evaluator(*modelOp.getBody()) {}

mlir::LogicalResult EquationExpander::run() {
  for (auto sectionOp : modelOp.getBody()->getOps<EquationSectionOp>()) {
    mlir::Region &region = sectionOp.getBodyRegion();

    if (!region.empty() && mlir::failed(expand(region.front(), true))) {
      return mlir::failure();
    }
  }

  return mlir::success();
}

mlir::LogicalResult EquationExpander::expand(mlir::Block &block,
                                             bool expandForEquations) {
  mlir::Operation *op = block.empty() ? nullptr : &block.front();

  while (op) {
    if (auto forOp = mlir::dyn_cast<ForEquationOp>(op);
        forOp && expandForEquations) {
      auto next = expandForEquation(forOp);

      if (mlir::failed(next)) {
        return mlir::failure();
      }

      op = *next;
      continue;
    }

    if (auto ifOp = mlir::dyn_cast<IfEquationOp>(op)) {
      auto next = expandIfEquation(ifOp, expandForEquations);

      if (mlir::failed(next)) {
        return mlir::failure();
      }

      op = *next;
      continue;
    }

    op = op->getNextNode();
  }

  return mlir::success();
}

mlir::FailureOr<mlir::Operation *>
EquationExpander::expandForEquation(ForEquationOp op) {
  if (op.hasImplicitRange()) {
    return mlir::emitError(op.getLoc())
           << "for-equations with implicit iteration range are not supported";
  }

  auto yieldOp =
      mlir::cast<YieldOp>(op.getRangeRegion().front().getTerminator());
  auto rangeValue = mlir::dyn_cast_or_null<ArrayValueAttr>(
      evaluator.evaluate(yieldOp.getValues()[0]));

  if (!rangeValue || rangeValue.getTensorType().getRank() != 1) {
    // A zero step makes the range not evaluable, even if known.
    if (auto rangeOp = yieldOp.getValues()[0].getDefiningOp<RangeOp>();
        rangeOp && rangeOp.getStep()) {
      mlir::Attribute step = evaluator.evaluate(rangeOp.getStep());
      auto integerStep = mlir::dyn_cast_or_null<IntegerAttr>(step);
      auto realStep = mlir::dyn_cast_or_null<RealAttr>(step);

      if ((integerStep && integerStep.getValue() == 0) ||
          (realStep && realStep.getValue().isZero())) {
        return mlir::emitError(op.getLoc())
               << "the step of a range can't be zero";
      }
    }

    return mlir::emitError(op.getLoc())
           << "the iteration range of the for-equation must be "
              "known at compile time";
  }

  auto values = llvm::to_vector(rangeValue.getElements());
  mlir::Operation *next = op->getNextNode();

  if (values.empty()) {
    op.erase();
    return next;
  }

  if (auto progression = getProgression(values);
      progression && !mustUnroll(op)) {
    setRange(op, rangeValue, *progression);

    if (mlir::failed(expand(op.getBodyRegion().front(), true))) {
      return mlir::failure();
    }

    return next;
  }

  mlir::Operation *first = unroll(op, values);
  return first ? first : next;
}

mlir::FailureOr<mlir::Operation *>
EquationExpander::expandIfEquation(IfEquationOp op, bool expandForEquations) {
  auto condition = mlir::dyn_cast_or_null<BooleanAttr>(
      evaluator.evaluateYield(op.getConditionRegion()));

  if (!condition) {
    // The branches are expanded, except for the for-equations, whose
    // equations can't be merged with the ones of the other branch.
    if (mlir::failed(expand(op.getThenRegion().front(), false))) {
      return mlir::failure();
    }

    if (!op.getElseRegion().empty() &&
        mlir::failed(expand(op.getElseRegion().front(), false))) {
      return mlir::failure();
    }

    return op->getNextNode();
  }

  mlir::Region &branch =
      condition.getValue() ? op.getThenRegion() : op.getElseRegion();

  mlir::Operation *next = op->getNextNode();
  mlir::Operation *first = nullptr;

  // The equations of the selected branch are moved in place of the
  // if-equation, and then expanded as the other ones.
  if (!branch.empty() && !branch.front().empty()) {
    first = &branch.front().front();

    op->getBlock()->getOperations().splice(mlir::Block::iterator(op),
                                           branch.front().getOperations());
  }

  op.erase();
  return first ? first : next;
}

bool EquationExpander::mustUnroll(ForEquationOp op) {
  mlir::Value induction = op.getInductionVariable();
  bool result = false;

  auto usesInduction = [&](mlir::Region &region) {
    return region
        .walk([&](mlir::Operation *nestedOp) {
          return llvm::is_contained(nestedOp->getOperands(), induction)
                     ? mlir::WalkResult::interrupt()
                     : mlir::WalkResult::advance();
        })
        .wasInterrupted();
  };

  op.getBodyRegion().walk([&](mlir::Operation *nestedOp) {
    if (auto forOp = mlir::dyn_cast<ForEquationOp>(nestedOp)) {
      result |= usesInduction(forOp.getRangeRegion());
    } else if (auto ifOp = mlir::dyn_cast<IfEquationOp>(nestedOp)) {
      result |= usesInduction(ifOp.getConditionRegion());
    }
  });

  return result;
}

mlir::Operation *
EquationExpander::unroll(ForEquationOp op,
                         llvm::ArrayRef<mlir::Attribute> values) {
  mlir::BlockArgument induction = op.getInductionVariable();
  mlir::Type inductionType = induction.getType();
  mlir::Block &body = op.getBodyRegion().front();

  mlir::OpBuilder builder(op);
  mlir::Operation *first = nullptr;

  for (mlir::Attribute value : values) {
    mlir::Attribute converted = convertConstant(value, inductionType);
    auto attr = mlir::cast<mlir::TypedAttr>(converted ? converted : value);

    for (mlir::Operation &nestedOp : body) {
      // The induction variable is not mapped, so that its usages are found
      // within the copy and replaced by the value.
      mlir::Operation *clonedOp = builder.clone(nestedOp);

      if (!first) {
        first = clonedOp;
      }

      llvm::SmallVector<mlir::OpOperand *> uses;

      clonedOp->walk([&](mlir::Operation *user) {
        for (mlir::OpOperand &operand : user->getOpOperands()) {
          if (operand.get() == induction) {
            uses.push_back(&operand);
          }
        }
      });

      for (mlir::OpOperand *use : uses) {
        mlir::OpBuilder::InsertionGuard guard(builder);
        builder.setInsertionPoint(use->getOwner());
        use->set(builder.create<ConstantOp>(op.getLoc(), attr));
      }
    }
  }

  op.erase();
  return first;
}

void EquationExpander::setRange(ForEquationOp op, mlir::TypedAttr values,
                                const Progression &progression) {
  mlir::Block &rangeBlock = op.getRangeRegion().front();
  mlir::Location loc = rangeBlock.getTerminator()->getLoc();

  while (!rangeBlock.empty()) {
    rangeBlock.back().erase();
  }

  mlir::OpBuilder builder = mlir::OpBuilder::atBlockEnd(&rangeBlock);
  mlir::MLIRContext *context = builder.getContext();
  mlir::Value range;

  // The ranges of integers are kept as ranges, with positive step.
  if (mlir::isa<IntegerType>(op.getInductionVariable().getType())) {
    int64_t from = progression.from;
    int64_t to = progression.to;
    int64_t step = progression.step;

    if (step < 0) {
      std::swap(from, to);
      step = -step;
    }

    auto createInteger = [&](int64_t value) -> mlir::Value {
      return builder.create<ConstantOp>(loc, IntegerAttr::get(context, value));
    };

    mlir::Value fromValue = createInteger(from);
    mlir::Value toValue = createInteger(to);
    mlir::Value stepValue = createInteger(step);
    int64_t size = (to - from) / step + 1;

    range = builder.create<RangeOp>(
        loc, mlir::RankedTensorType::get({size}, IntegerType::get(context)),
        fromValue, toValue, stepValue);
  } else {
    range = builder.create<ConstantOp>(loc, values);
  }

  builder.create<YieldOp>(loc, range);
}

std::optional<Progression>
EquationExpander::getProgression(llvm::ArrayRef<mlir::Attribute> values) {
  llvm::SmallVector<int64_t> integers;

  for (mlir::Attribute value : values) {
    if (auto intAttr = mlir::dyn_cast<IntegerAttr>(value)) {
      integers.push_back(intAttr.getValue());
    } else if (auto enumAttr = mlir::dyn_cast<EnumLiteralAttr>(value)) {
      integers.push_back(enumAttr.getOrdinal());
    } else {
      return std::nullopt;
    }
  }

  if (integers.empty()) {
    return std::nullopt;
  }

  if (integers.size() == 1) {
    return Progression{integers[0], integers[0], 1};
  }

  int64_t step = integers[1] - integers[0];

  if (step == 0) {
    return std::nullopt;
  }

  for (size_t i = 2; i < integers.size(); ++i) {
    if (integers[i] - integers[i - 1] != step) {
      return std::nullopt;
    }
  }

  return Progression{integers.front(), integers.back(), step};
}

//===---------------------------------------------------------------------===//
// Pass
//===---------------------------------------------------------------------===//

namespace {
class EquationExpansionPass
    : public mlir::modelica::impl::EquationExpansionPassBase<
          EquationExpansionPass> {
public:
  using EquationExpansionPassBase<
      EquationExpansionPass>::EquationExpansionPassBase;

  void runOnOperation() override;
};
} // namespace

void EquationExpansionPass::runOnOperation() {
  for (ModelOp modelOp : getOperation().getOps<ModelOp>()) {
    if (mlir::failed(EquationExpander(modelOp).run())) {
      return signalPassFailure();
    }
  }
}
