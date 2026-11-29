#include "marco/Frontend/Passes/AggressiveLICM.h"
#include "mlir/Analysis/AliasAnalysis.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/Interfaces/LoopLikeInterface.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Transforms/LoopInvariantCodeMotionUtils.h"
#include "mlir/Transforms/Passes.h"
#include "llvm/ADT/DenseSet.h"

namespace marco::frontend {
#define GEN_PASS_DEF_AGGRESSIVELICMPASS
#include "marco/Frontend/Passes.h.inc"
} // namespace marco::frontend

using namespace ::marco::frontend;

namespace {
/// The memory that may be modified by a loop.
struct LoopEffects {
  /// Whether some operations may write to unknown locations.
  bool writesUnknownMemory = false;

  /// Whether some operations may free unknown locations.
  bool freesUnknownMemory = false;

  llvm::SmallVector<mlir::Value> written;
  llvm::SmallVector<mlir::Value> freed;
};

LoopEffects getLoopEffects(mlir::Operation *loop) {
  LoopEffects result;

  loop->walk([&](mlir::Operation *op) {
    auto effectsInterface = mlir::dyn_cast<mlir::MemoryEffectOpInterface>(op);

    if (!effectsInterface) {
      // The nested operations are visited by the walk. Anything else may write
      // anywhere. It's instead assumed not to free the buffers it's given, as
      // functions don't own their arguments.
      if (!op->hasTrait<mlir::OpTrait::HasRecursiveMemoryEffects>()) {
        result.writesUnknownMemory = true;
      }

      return;
    }

    llvm::SmallVector<mlir::MemoryEffects::EffectInstance> effects;
    effectsInterface.getEffects(effects);

    for (const auto &effect : effects) {
      mlir::Value value = effect.getValue();

      if (mlir::isa<mlir::MemoryEffects::Write>(effect.getEffect())) {
        if (value) {
          result.written.push_back(value);
        } else {
          result.writesUnknownMemory = true;
        }
      } else if (mlir::isa<mlir::MemoryEffects::Free>(effect.getEffect())) {
        if (value) {
          result.freed.push_back(value);
        } else {
          result.freesUnknownMemory = true;
        }
      }
    }
  });

  return result;
}

/// Get whether a buffer, or a view of it, is given to a terminator or stored,
/// thus possibly outliving the iteration that allocated it.
bool mayOutliveIteration(mlir::Value buffer) {
  llvm::SmallVector<mlir::Value> pending{buffer};
  llvm::SmallDenseSet<mlir::Value> visited;

  while (!pending.empty()) {
    mlir::Value current = pending.pop_back_val();

    if (!visited.insert(current).second) {
      continue;
    }

    for (mlir::Operation *user : current.getUsers()) {
      if (user->hasTrait<mlir::OpTrait::IsTerminator>()) {
        return true;
      }

      if (auto storeOp = mlir::dyn_cast<mlir::memref::StoreOp>(user);
          storeOp && storeOp.getValueToStore() == current) {
        return true;
      }

      for (mlir::Value result : user->getResults()) {
        if (mlir::isa<mlir::BaseMemRefType>(result.getType())) {
          pending.push_back(result);
        }
      }
    }
  }

  return false;
}

/// Get whether the operations at the top level of the body of a loop are
/// known to be executed at least once.
bool runsAtLeastOnce(mlir::LoopLikeOpInterface loop) {
  llvm::SmallVector<mlir::Region *> regions = loop.getLoopRegions();

  // Loops such as 'while' ones may not execute all their regions.
  if (regions.size() != 1 || !regions.front()->hasOneBlock()) {
    return false;
  }

  auto lowerBounds = loop.getLoopLowerBounds();
  auto upperBounds = loop.getLoopUpperBounds();
  auto steps = loop.getLoopSteps();

  if (!lowerBounds || !upperBounds || !steps || lowerBounds->empty()) {
    return false;
  }

  return llvm::all_of(
      llvm::zip_equal(*lowerBounds, *upperBounds, *steps), [](auto dimension) {
        auto [lowerBound, upperBound, step] = dimension;
        auto lower = mlir::getConstantIntValue(lowerBound);
        auto upper = mlir::getConstantIntValue(upperBound);
        auto increment = mlir::getConstantIntValue(step);

        return lower && upper && increment && *increment > 0 && *lower < *upper;
      });
}

bool canBeHoisted(mlir::Operation *op, const LoopEffects &loopEffects,
                  bool loopRuns, mlir::AliasAnalysis &aliasAnalysis) {
  if (mlir::isMemoryEffectFree(op) && mlir::isSpeculatable(op)) {
    return true;
  }

  auto effectsInterface = mlir::dyn_cast<mlir::MemoryEffectOpInterface>(op);

  if (!effectsInterface || op->getNumRegions() != 0) {
    return false;
  }

  auto mayAlias = [&](mlir::Value value, llvm::ArrayRef<mlir::Value> others) {
    return llvm::any_of(others, [&](mlir::Value other) {
      return !aliasAnalysis.alias(value, other).isNo();
    });
  };

  llvm::SmallVector<mlir::MemoryEffects::EffectInstance> effects;
  effectsInterface.getEffects(effects);

  bool isStaticAllocation = !effects.empty() && op->getNumOperands() == 0;

  for (const auto &effect : effects) {
    mlir::Value value = effect.getValue();

    if (mlir::isa<mlir::MemoryEffects::Read>(effect.getEffect())) {
      isStaticAllocation = false;

      if (loopEffects.writesUnknownMemory || loopEffects.freesUnknownMemory) {
        return false;
      }

      // Without a value, any location may be read.
      if (!value) {
        if (!loopEffects.written.empty() || !loopEffects.freed.empty()) {
          return false;
        }
      } else if (mayAlias(value, loopEffects.written) ||
                 mayAlias(value, loopEffects.freed)) {
        return false;
      }
    } else if (mlir::isa<mlir::MemoryEffects::Allocate>(effect.getEffect())) {
      if (!value || loopEffects.freesUnknownMemory ||
          mayAlias(value, loopEffects.freed) || mayOutliveIteration(value)) {
        return false;
      }
    } else {
      // Writes and deallocations must happen at each iteration.
      return false;
    }
  }

  return loopRuns || isStaticAllocation || mlir::isSpeculatable(op);
}

class AggressiveLICMPass
    : public marco::frontend::impl::AggressiveLICMPassBase<AggressiveLICMPass> {
public:
  using AggressiveLICMPassBase::AggressiveLICMPassBase;

  void runOnOperation() override;
};
} // namespace

void AggressiveLICMPass::runOnOperation() {
  auto &aliasAnalysis = getAnalysis<mlir::AliasAnalysis>();

  // The inner loops are processed first, so that what's moved out of them can
  // also be moved out of the outer ones.
  getOperation()->walk([&](mlir::LoopLikeOpInterface loopLike) {
    // Writes and deallocations are never moved, thus they need to be collected
    // only once per loop.
    LoopEffects loopEffects = getLoopEffects(loopLike);
    bool loopRuns = runsAtLeastOnce(loopLike);

    mlir::moveLoopInvariantCode(
        loopLike.getLoopRegions(),
        [&](mlir::Value value, mlir::Region *) {
          return loopLike.isDefinedOutsideOfLoop(value);
        },
        [&](mlir::Operation *op, mlir::Region *) {
          return canBeHoisted(op, loopEffects, loopRuns, aliasAnalysis);
        },
        [&](mlir::Operation *op, mlir::Region *) {
          loopLike.moveOutOfLoop(op);
        });
  });
}

namespace marco::frontend {
std::unique_ptr<mlir::Pass> createAggressiveLICMPass() {
  return std::make_unique<AggressiveLICMPass>();
}
} // namespace marco::frontend
