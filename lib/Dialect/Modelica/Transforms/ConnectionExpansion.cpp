#include "marco/Dialect/Modelica/Transforms/ConnectionExpansion.h"
#include "marco/Dialect/Modelica/IR/ConstantFolding.h"
#include "marco/Dialect/Modelica/IR/Dialect.h"
#include "marco/Dialect/Modelica/Transforms/ConnectionExpansion/AccessFunctionUtils.h"
#include "marco/Dialect/Modelica/Transforms/ConnectionExpansion/ConnectionEquations.h"
#include "marco/Dialect/Modelica/Transforms/ConnectionExpansion/ConnectionGraph.h"
#include "marco/Dialect/Modelica/Transforms/ExpressionInterpreter.h"
#include "mlir/IR/AffineExpr.h"
#include "mlir/IR/AffineMap.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/TypeUtilities.h"
#include <map>

namespace mlir::modelica {
#define GEN_PASS_DEF_CONNECTIONEXPANSIONPASS
#include "marco/Dialect/Modelica/Transforms/Passes.h.inc"
} // namespace mlir::modelica

using namespace ::mlir::modelica;
using namespace ::mlir::modelica::connection;

namespace {
/// Primitive variable of the instance tree.
struct Variable {
  mutable VariableOp op;

  /// The operations from the model to the variable.
  llvm::SmallVector<mlir::Operation *> path;

  /// Number of dimensions of each operation of the path.
  llvm::SmallVector<unsigned> ranks;

  /// Dimensions of the enclosing instances followed by the ones of the
  /// variable.
  llvm::SmallVector<int64_t> shape;
};

/// Connector referenced by a connect-equation: the instance or variable, and
/// the indices of the dimensions of the operations from the model to it, as
/// affine functions of the equation indices. The equation indices are the
/// iterators of the enclosing for-equations, followed by one dimension for
/// each dimension of the connector that is not selected by a scalar index.
struct ConnectorAccess {
  mlir::Operation *op;
  llvm::SmallVector<mlir::AffineExpr> indices;

  /// Sizes of the dimensions not selected by a scalar index.
  llvm::SmallVector<int64_t> sliceSizes;

  /// Whether the sizes of some slices depend on the iterators, and are known
  /// only once the iterators have a value.
  bool hasDependentSizes = false;
};

/// Primitive variable within a connector, identified by its path relative
/// to the connector.
struct Leaf {
  std::string relativePath;
  unsigned variable;

  /// Number of the dimensions belonging to the connector.
  unsigned numPrefixDims;
};

/// Values along a dimension of the equation indices: a list of disjoint
/// ranges.
using DimensionRanges = llvm::SmallVector<marco::modeling::Range, 1>;

/// Indices of the iterators of nested for-equations, possibly followed by the
/// sliced dimensions of the connectors, as a list of disjoint boxes. Indices
/// without dimensions are the single index 0, as the ones of scalar
/// equations.
using EquationBoxes =
    llvm::SmallVector<marco::modeling::MultidimensionalRange, 1>;

/// State of the expansion of the connections of a model.
struct ExpansionState {
  explicit ExpansionState(ModelOp modelOp)
      : modelOp(modelOp), graph(modelOp.getContext()) {}

  ModelOp modelOp;
  llvm::SmallVector<Variable> variables;
  llvm::DenseMap<mlir::Operation *, unsigned> variableIds;
  llvm::DenseMap<mlir::Operation *, llvm::SmallVector<Leaf>> leaves;

  ConnectionGraph graph;
  std::map<std::pair<unsigned, bool>, VertexId> vertexIds;

  /// Elements of the outside vertices reached by the connect-equations. The
  /// other ones don't belong to any connection set.
  llvm::DenseMap<VertexId, marco::modeling::IndexSet> reachedIndices;
};

class ConnectionExpansionPass final
    : public mlir::modelica::impl::ConnectionExpansionPassBase<
          ConnectionExpansionPass> {
public:
  using ConnectionExpansionPassBase<
      ConnectionExpansionPass>::ConnectionExpansionPassBase;

  void runOnOperation() override;

private:
  /// Replace the connect-equations of a model with the equations of its
  /// connection sets.
  mlir::LogicalResult processModelOp(ModelOp modelOp);

  /// Collect the primitive variables of the instance tree rooted in an
  /// operation, together with the path of operations leading to them.
  void collectVariables(ExpansionState &state, mlir::Operation *op,
                        llvm::SmallVectorImpl<mlir::Operation *> &path);

  /// Add to the connection graph the edges of a connect-equation, one for
  /// each pair of connected primitive variables.
  mlir::LogicalResult processConnect(ExpansionState &state,
                                     ConnectOp connectOp);

  /// Resolve a connector. The sizes of the slices are computed by the
  /// interpreter knowing the values of the iterators, if given.
  mlir::LogicalResult resolveConnector(
      ModelOp modelOp, ConnectOp connectOp, mlir::Value value,
      llvm::ArrayRef<mlir::Value> iterators, ExpressionInterpreter &interpreter,
      ExpressionInterpreter *iteratorsInterpreter, ConnectorAccess &access);

  /// Get the primitive variables within a connector, which is either an
  /// instance or a variable.
  llvm::ArrayRef<Leaf> getLeaves(ExpansionState &state, mlir::Operation *op);

  /// Get the vertex of a primitive variable, creating it if needed. Return
  /// std::nullopt if the variable has no elements.
  std::optional<VertexId> getVertex(ExpansionState &state, unsigned variable,
                                    bool outside);

  /// Add the edge connecting two primitive variables for the given equation
  /// indices: the boxes, having 'numOfBoxDims' dimensions, followed by the
  /// dimensions of the variables. The indices of each side are affine
  /// functions of the equation indices.
  mlir::LogicalResult
  addEdge(ExpansionState &state, ConnectOp connectOp,
          llvm::ArrayRef<marco::modeling::MultidimensionalRange> connectBoxes,
          size_t numOfBoxDims,
          llvm::ArrayRef<marco::modeling::Range> dimensions,
          unsigned lhsVariable, bool lhsOutside,
          llvm::ArrayRef<mlir::AffineExpr> lhsIndices, unsigned rhsVariable,
          bool rhsOutside, llvm::ArrayRef<mlir::AffineExpr> rhsIndices);

  /// Emit the equations of the connection sets into a new equation section of
  /// the model.
  void emitEquations(ExpansionState &state,
                     const ConnectionEquations &equations);

  /// Emit the reference to an element of a primitive variable, given the
  /// indices of all the dimensions of its path.
  mlir::Value emitReference(llvm::ArrayRef<Variable> variables,
                            mlir::OpBuilder &builder, mlir::Location loc,
                            unsigned variable,
                            llvm::ArrayRef<mlir::Value> indices);

  /// Emit the indices of a vertex given by an access function, whose
  /// dimensions are replaced by the given affine expressions of the
  /// iterators.
  llvm::SmallVector<mlir::Value>
  emitIndices(ExpansionState &state, mlir::OpBuilder &builder,
              mlir::Location loc, VertexId vertex,
              const marco::modeling::AccessFunction &accessFunction,
              llvm::ArrayRef<mlir::AffineExpr> replacements,
              llvm::ArrayRef<mlir::Value> iterators);
};

/// Get the dimensions of an instance or variable.
llvm::ArrayRef<int64_t> getOpShape(mlir::Operation *op) {
  if (auto instanceOp = mlir::dyn_cast<InstanceOp>(op)) {
    return instanceOp.getShape();
  }

  auto variableOp = mlir::cast<VariableOp>(op);

  if (auto shapedType =
          mlir::dyn_cast<mlir::ShapedType>(variableOp.getType())) {
    return shapedType.getShape();
  }

  return {};
}

mlir::Type getOpType(mlir::Operation *op) {
  if (auto instanceOp = mlir::dyn_cast<InstanceOp>(op)) {
    return instanceOp.getType();
  }

  return mlir::cast<VariableOp>(op).getType();
}

llvm::StringRef getComponentName(mlir::Operation *op) {
  return mlir::SymbolTable::getSymbolName(op).getValue();
}

mlir::Operation *lookupChild(mlir::Operation *parent, llvm::StringRef name) {
  return mlir::SymbolTable::lookupSymbolIn(parent, name);
}

/// Get the index computed by an expression as an affine function of the
/// iterators, if it is one. The expressions not depending on the iterators
/// are evaluated.
std::optional<mlir::AffineExpr>
getAffineIndex(mlir::Value index, llvm::ArrayRef<mlir::Value> iterators,
               ExpressionInterpreter &interpreter) {
  mlir::MLIRContext *context = index.getContext();

  if (const auto *it = llvm::find(iterators, index); it != iterators.end()) {
    return mlir::getAffineDimExpr(it - iterators.begin(), context);
  }

  if (mlir::Attribute value = interpreter.evaluate(index)) {
    if (std::optional<int64_t> position = getIndexValue(value)) {
      return mlir::getAffineConstantExpr(*position, context);
    }

    return std::nullopt;
  }

  mlir::Operation *op = index.getDefiningOp();

  if (!op || !mlir::isa<AddOp, SubOp, NegateOp, MulOp>(op)) {
    return std::nullopt;
  }

  llvm::SmallVector<mlir::AffineExpr, 2> operands;

  for (mlir::Value operand : op->getOperands()) {
    std::optional<mlir::AffineExpr> expr =
        getAffineIndex(operand, iterators, interpreter);

    if (!expr) {
      return std::nullopt;
    }

    operands.push_back(*expr);
  }

  if (mlir::isa<AddOp>(op)) {
    return operands[0] + operands[1];
  }

  if (mlir::isa<SubOp>(op)) {
    return operands[0] - operands[1];
  }

  if (mlir::isa<NegateOp>(op)) {
    return -operands[0];
  }

  if (!mlir::isa<mlir::AffineConstantExpr>(operands[0]) &&
      !mlir::isa<mlir::AffineConstantExpr>(operands[1])) {
    return std::nullopt;
  }

  return operands[0] * operands[1];
}

/// Check whether a value depends on the given ones.
bool dependsOn(mlir::Value value, llvm::ArrayRef<mlir::Value> values) {
  if (llvm::is_contained(values, value)) {
    return true;
  }

  mlir::Operation *op = value.getDefiningOp();

  return op && llvm::any_of(op->getOperands(), [&](mlir::Value operand) {
           return dependsOn(operand, values);
         });
}

/// Append a sequence of positions to the ranges of a dimension, merging the
/// consecutive ones.
void appendPosition(DimensionRanges &ranges, int64_t position) {
  if (!ranges.empty() && ranges.back().getEnd() == position) {
    ranges.back() =
        marco::modeling::Range(ranges.back().getBegin(), position + 1);
  } else {
    ranges.emplace_back(position, position + 1);
  }
}

/// Add the boxes made of the combinations of the ranges of each dimension.
/// Nothing is added if a dimension has no ranges, while the single index 0 is
/// added if there are no dimensions.
void addCombinations(llvm::ArrayRef<DimensionRanges> dimensions,
                     EquationBoxes &boxes) {
  if (dimensions.empty()) {
    boxes.emplace_back(llvm::ArrayRef(marco::modeling::Range(0, 1)));
    return;
  }

  if (llvm::any_of(dimensions, [](const DimensionRanges &ranges) {
        return ranges.empty();
      })) {
    return;
  }

  llvm::SmallVector<size_t> counters(dimensions.size(), 0);

  while (true) {
    llvm::SmallVector<marco::modeling::Range, 3> ranges;

    for (auto [dimension, counter] : llvm::zip_equal(dimensions, counters)) {
      ranges.push_back(dimension[counter]);
    }

    boxes.emplace_back(ranges);
    size_t pos = dimensions.size();

    while (pos > 0 && ++counters[pos - 1] == dimensions[pos - 1].size()) {
      counters[--pos] = 0;
    }

    if (pos == 0) {
      return;
    }
  }
}

/// Append dimensions to a box of equation indices having 'rank' dimensions.
marco::modeling::MultidimensionalRange
appendDimensions(const marco::modeling::MultidimensionalRange &box, size_t rank,
                 llvm::ArrayRef<marco::modeling::Range> dimensions) {
  if (dimensions.empty()) {
    return box;
  }

  // The single index 0 of the indices without dimensions is dropped.
  if (rank == 0) {
    return marco::modeling::MultidimensionalRange(dimensions);
  }

  return box.append(marco::modeling::MultidimensionalRange(dimensions));
}

void ConnectionExpansionPass::collectVariables(
    ExpansionState &state, mlir::Operation *op,
    llvm::SmallVectorImpl<mlir::Operation *> &path) {
  for (mlir::Operation &nestedOp : op->getRegion(0).getOps()) {
    if (auto instanceOp = mlir::dyn_cast<InstanceOp>(nestedOp)) {
      path.push_back(instanceOp);
      collectVariables(state, instanceOp, path);
      path.pop_back();
      continue;
    }

    if (auto variableOp = mlir::dyn_cast<VariableOp>(nestedOp)) {
      Variable &variable = state.variables.emplace_back();
      variable.op = variableOp;
      variable.path.assign(path.begin(), path.end());
      variable.path.push_back(variableOp);

      for (mlir::Operation *pathOp : variable.path) {
        llvm::ArrayRef<int64_t> shape = getOpShape(pathOp);
        variable.ranks.push_back(shape.size());
        variable.shape.append(shape.begin(), shape.end());
      }

      state.variableIds[variableOp] = state.variables.size() - 1;
    }
  }
}

llvm::ArrayRef<Leaf> ConnectionExpansionPass::getLeaves(ExpansionState &state,
                                                        mlir::Operation *op) {
  if (auto it = state.leaves.find(op); it != state.leaves.end()) {
    return it->second;
  }

  llvm::SmallVector<Leaf> result;

  if (auto variableOp = mlir::dyn_cast<VariableOp>(op)) {
    // The indices of the connector cover all the dimensions of the variable.
    unsigned id = state.variableIds.lookup(variableOp);
    result.push_back(
        Leaf{"", id, static_cast<unsigned>(state.variables[id].shape.size())});
  } else {
    for (mlir::Operation &nested : op->getRegion(0).front()) {
      if (!mlir::isa<InstanceOp, VariableOp>(nested)) {
        continue;
      }

      for (const Leaf &leaf : getLeaves(state, &nested)) {
        Leaf &newLeaf = result.emplace_back(leaf);
        newLeaf.relativePath =
            getComponentName(&nested).str() +
            (leaf.relativePath.empty() ? "" : "." + leaf.relativePath);
      }
    }

    // The dimensions of the connector are the ones of the path up to it.
    unsigned prefix = 0;

    if (!result.empty()) {
      const Variable &variable = state.variables[result.front().variable];

      for (auto [pathOp, rank] :
           llvm::zip_equal(variable.path, variable.ranks)) {
        prefix += rank;

        if (pathOp == op) {
          break;
        }
      }
    }

    for (Leaf &leaf : result) {
      leaf.numPrefixDims = prefix;
    }
  }

  return state.leaves[op] = std::move(result);
}

std::optional<VertexId>
ConnectionExpansionPass::getVertex(ExpansionState &state, unsigned variable,
                                   bool outside) {
  auto key = std::make_pair(variable, outside);

  if (auto it = state.vertexIds.find(key); it != state.vertexIds.end()) {
    return it->second;
  }

  // Scalar variables have a single element, with index 0.
  llvm::SmallVector<marco::modeling::Range, 3> ranges;

  for (int64_t size : state.variables[variable].shape) {
    if (size <= 0) {
      return std::nullopt;
    }

    ranges.emplace_back(0, size);
  }

  if (ranges.empty()) {
    ranges.emplace_back(0, 1);
  }

  Vertex vertex;
  vertex.variable = variable;
  vertex.outside = outside;

  vertex.isFlow =
      state.variables[variable].op.getConnectorKind() == ConnectorKind::flow;

  vertex.indices =
      marco::modeling::IndexSet(marco::modeling::MultidimensionalRange(ranges));

  VertexId id = state.graph.addVertex(std::move(vertex));
  state.vertexIds[key] = id;
  return id;
}

/// Get the range yielded by a for-equation, if it is explicit.
static mlir::Value getLoopRange(ForEquationOp loop) {
  if (loop.hasImplicitRange()) {
    return nullptr;
  }

  return mlir::cast<YieldOp>(loop.getRangeRegion().front().getTerminator())
      .getValues()[0];
}

/// Evaluate the range of a for-equation. Return false if it can't be
/// evaluated.
static bool evaluateLoopRange(ForEquationOp loop,
                              ExpressionInterpreter &interpreter,
                              DimensionRanges &ranges) {
  mlir::Value range = getLoopRange(loop);
  auto sequences = range ? interpreter.evaluatePositions(range) : std::nullopt;

  if (!sequences) {
    return false;
  }

  for (const ExpressionInterpreter::PositionSequence &sequence : *sequences) {
    if (sequence.step == 1) {
      if (!ranges.empty() && ranges.back().getEnd() == sequence.first) {
        ranges.back() =
            marco::modeling::Range(ranges.back().getBegin(), sequence.last + 1);
      } else {
        ranges.emplace_back(sequence.first, sequence.last + 1);
      }

      continue;
    }

    // TODO: keep compact once ranges with a step are supported.
    for (int64_t value = sequence.first;
         sequence.step > 0 ? value <= sequence.last : value >= sequence.last;
         value += sequence.step) {
      appendPosition(ranges, value);
    }
  }

  return true;
}

/// Enumerate the combinations of values of the iterators of the first
/// 'numOfEnumerated' for-equations. The callback gets an interpreter knowing
/// their values, and the single range of each dimension of the point they
/// form.
static mlir::LogicalResult enumerateIterators(
    llvm::ArrayRef<ForEquationOp> loops, size_t numOfEnumerated,
    llvm::function_ref<mlir::LogicalResult(ExpressionInterpreter &,
                                           llvm::ArrayRef<DimensionRanges>)>
        callback) {
  llvm::SmallVector<mlir::Attribute> values;
  llvm::SmallVector<DimensionRanges> point;

  std::function<mlir::LogicalResult(size_t)> enumerate =
      [&](size_t depth) -> mlir::LogicalResult {
    // A new interpreter is used for each combination of values, as the
    // evaluated values are cached.
    ExpressionInterpreter interpreter;

    for (auto [i, value] : llvm::enumerate(values)) {
      interpreter.setValue(ForEquationOp(loops[i]).getInductionVariable(),
                           value);
    }

    if (depth == numOfEnumerated) {
      return callback(interpreter, point);
    }

    ForEquationOp loop = loops[depth];

    auto emitRangeError = [&]() {
      return mlir::emitError(loop.getLoc(),
                             "can't evaluate the range of the for-equation "
                             "containing connect-equations");
    };

    mlir::Value range = getLoopRange(loop);
    mlir::Attribute rangeValue = range ? interpreter.evaluate(range) : nullptr;

    if (!rangeValue) {
      return emitRangeError();
    }

    for (mlir::Attribute value : getConstantElements(rangeValue)) {
      std::optional<int64_t> position = getIndexValue(value);

      if (!position) {
        return emitRangeError();
      }

      values.push_back(value);
      point.push_back({marco::modeling::Range(*position, *position + 1)});

      if (mlir::failed(enumerate(depth + 1))) {
        return mlir::failure();
      }

      values.pop_back();
      point.pop_back();
    }

    return mlir::success();
  };

  return enumerate(0);
}

/// Compute the values taken by the iterators of nested for-equations,
/// outermost first.
static mlir::LogicalResult getLoopIndices(llvm::ArrayRef<ForEquationOp> loops,
                                          EquationBoxes &boxes) {
  // Ranges not depending on the iterators of the enclosing for-equations
  // are combined with each other.
  {
    ExpressionInterpreter interpreter;
    llvm::SmallVector<DimensionRanges> dimensions;

    if (llvm::all_of(loops, [&](ForEquationOp loop) {
          return evaluateLoopRange(loop, interpreter,
                                   dimensions.emplace_back());
        })) {
      addCombinations(dimensions, boxes);
      return mlir::success();
    }
  }

  // Otherwise, the ranges are evaluated for each combination of values of
  // the iterators of the enclosing for-equations, which are enumerated.
  // TODO: keep compact, e.g. by representing the ranges symbolically in
  // terms of the iterators.
  ForEquationOp innermost = loops.back();

  return enumerateIterators(
      loops, loops.size() - 1,
      [&](ExpressionInterpreter &interpreter,
          llvm::ArrayRef<DimensionRanges> point) -> mlir::LogicalResult {
        llvm::SmallVector<DimensionRanges> dimensions(point);

        if (!evaluateLoopRange(innermost, interpreter,
                               dimensions.emplace_back())) {
          return mlir::emitError(innermost.getLoc(),
                                 "can't evaluate the range of the "
                                 "for-equation containing "
                                 "connect-equations");
        }

        addCombinations(dimensions, boxes);
        return mlir::success();
      });
}

mlir::LogicalResult ConnectionExpansionPass::resolveConnector(
    ModelOp modelOp, ConnectOp connectOp, mlir::Value value,
    llvm::ArrayRef<mlir::Value> iterators, ExpressionInterpreter &interpreter,
    ExpressionInterpreter *iteratorsInterpreter, ConnectorAccess &access) {
  llvm::SmallVector<mlir::Operation *> chain;
  mlir::Value current = value;

  while (mlir::Operation *definingOp = current.getDefiningOp()) {
    chain.push_back(definingOp);

    if (auto memberOp = mlir::dyn_cast<MemberOp>(definingOp)) {
      current = memberOp.getObject();
    } else if (auto subscriptOp = mlir::dyn_cast<SubscriptOp>(definingOp)) {
      current = subscriptOp.getArray();
    } else if (mlir::isa<RefOp>(definingOp)) {
      break;
    } else {
      return mlir::emitError(value.getLoc()) << "invalid connector reference";
    }
  }

  std::reverse(chain.begin(), chain.end());

  if (chain.empty() || !mlir::isa<RefOp>(chain.front()) ||
      !mlir::cast<RefOp>(chain.front()).hasSimpleName()) {
    return mlir::emitError(value.getLoc()) << "invalid connector reference";
  }

  mlir::MLIRContext *context = value.getContext();

  auto emitNonAffineError = [&]() {
    // TODO: enumerate the indices once Modelica expressions can be
    // evaluated.
    return mlir::emitError(connectOp.getLoc(),
                           "non-affine indices in connect-equations are "
                           "not supported yet");
  };

  // Indices selected along each dimension of the last operation of the
  // path: either a scalar index, or a slice made of 'size' indices starting
  // from 'start' with the given step. A missing selection denotes the whole
  // dimension.
  struct Selection {
    mlir::AffineExpr start;
    int64_t step = 0;
    std::optional<int64_t> size;
  };

  mlir::Operation *lastOp = nullptr;
  llvm::SmallVector<std::optional<Selection>> selections;

  // Convert the selections of the last operation of the path to indices.
  auto flushLevel = [&]() {
    if (!lastOp) {
      return;
    }

    for (auto [size, selection] :
         llvm::zip_equal(getOpShape(lastOp), selections)) {
      if (selection && !selection->size) {
        access.indices.push_back(selection->start);
        continue;
      }

      mlir::AffineExpr dimension = mlir::getAffineDimExpr(
          iterators.size() + access.sliceSizes.size(), context);

      if (!selection) {
        access.indices.push_back(dimension);
        access.sliceSizes.push_back(size);
        continue;
      }

      access.indices.push_back(dimension * selection->step + selection->start);
      access.sliceSizes.push_back(*selection->size);
    }
  };

  auto addLevel = [&](mlir::Operation *op) {
    flushLevel();
    lastOp = op;
    selections.assign(getOpShape(op).size(), std::nullopt);
  };

  bool subscripted = false;

  for (mlir::Operation *op : chain) {
    if (auto refOp = mlir::dyn_cast<RefOp>(op)) {
      mlir::Operation *child = lookupChild(modelOp, refOp.getSimpleName());

      if (!child) {
        return mlir::emitError(refOp.getLoc(), "unknown component '")
               << refOp.getName() << "'";
      }

      addLevel(child);
      subscripted = false;
      continue;
    }

    if (auto memberOp = mlir::dyn_cast<MemberOp>(op)) {
      mlir::Operation *child = mlir::isa<InstanceOp>(lastOp)
                                   ? lookupChild(lastOp, memberOp.getMember())
                                   : nullptr;

      if (!child) {
        return mlir::emitError(memberOp.getLoc(), "unknown component '")
               << memberOp.getMember() << "'";
      }

      addLevel(child);
      subscripted = false;
      continue;
    }

    auto subscriptOp = mlir::cast<SubscriptOp>(op);

    if (subscripted) {
      return mlir::emitError(value.getLoc()) << "invalid connector reference";
    }

    subscripted = true;
    auto index = subscriptOp.getIndices().begin();

    for (auto [dim, isColon] : llvm::enumerate(subscriptOp.getColons())) {
      if (isColon) {
        continue;
      }

      mlir::Value indexValue = *index++;

      if (!mlir::isa<mlir::ShapedType>(indexValue.getType())) {
        std::optional<mlir::AffineExpr> expr =
            getAffineIndex(indexValue, iterators, interpreter);

        if (!expr) {
          return emitNonAffineError();
        }

        selections[dim] = Selection{*expr, 0, std::nullopt};
        continue;
      }

      // Slices given by ranges.
      if (auto rangeOp = indexValue.getDefiningOp<RangeOp>()) {
        std::optional<mlir::AffineExpr> start =
            getAffineIndex(rangeOp.getStart(), iterators, interpreter);

        std::optional<int64_t> step = 1;

        if (rangeOp.getStep()) {
          mlir::Attribute stepValue = interpreter.evaluate(rangeOp.getStep());
          step = stepValue ? getIntegerValue(stepValue) : std::nullopt;
        }

        auto rangeType = mlir::cast<mlir::ShapedType>(rangeOp.getType());
        std::optional<int64_t> size;

        if (rangeType.hasStaticShape()) {
          size = rangeType.getDimSize(0);
        } else if (step && *step != 0) {
          // The size is computed from the bounds, without enumerating the
          // indices.
          ExpressionInterpreter &sizeInterpreter =
              iteratorsInterpreter ? *iteratorsInterpreter : interpreter;

          mlir::Attribute startValue =
              sizeInterpreter.evaluate(rangeOp.getStart());

          mlir::Attribute stopValue =
              sizeInterpreter.evaluate(rangeOp.getStop());

          std::optional<int64_t> first =
              startValue ? getIndexValue(startValue) : std::nullopt;

          std::optional<int64_t> last =
              stopValue ? getIndexValue(stopValue) : std::nullopt;

          if (first && last) {
            // The bounds pointing against the step give an empty slice, even
            // when their distance is less than the step.
            if (*step > 0 ? *last < *first : *last > *first) {
              size = 0;
            } else {
              size = (*last - *first) / *step + 1;
            }
          } else if (!iteratorsInterpreter &&
                     (dependsOn(rangeOp.getStart(), iterators) ||
                      dependsOn(rangeOp.getStop(), iterators))) {
            // The size is computed for each value of the iterators.
            access.hasDependentSizes = true;
            size = 0;
          }
        }

        if (!start || !step || !size) {
          return emitNonAffineError();
        }

        selections[dim] = Selection{*start, *step, *size};
        continue;
      }

      // Slices given by constant vectors, which must be made of equally
      // spaced indices. Their elements are written in the code, so they are
      // few.
      mlir::Attribute vector = interpreter.evaluate(indexValue);

      if (!vector) {
        return emitNonAffineError();
      }

      llvm::SmallVector<int64_t> positions;

      for (mlir::Attribute element : getConstantElements(vector)) {
        std::optional<int64_t> position = getIndexValue(element);

        if (!position) {
          return mlir::emitError(subscriptOp.getLoc(),
                                 "invalid index of the connector");
        }

        positions.push_back(*position);
      }

      int64_t step = positions.size() > 1 ? positions[1] - positions[0] : 1;

      for (size_t i = 1; i < positions.size(); ++i) {
        if (positions[i] - positions[i - 1] != step) {
          return emitNonAffineError();
        }
      }

      selections[dim] =
          Selection{mlir::getAffineConstantExpr(
                        positions.empty() ? 0 : positions[0], context),
                    step, static_cast<int64_t>(positions.size())};
    }
  }

  flushLevel();
  access.op = lastOp;
  return mlir::success();
}

mlir::LogicalResult ConnectionExpansionPass::addEdge(
    ExpansionState &state, ConnectOp connectOp,
    llvm::ArrayRef<marco::modeling::MultidimensionalRange> connectBoxes,
    size_t numOfBoxDims, llvm::ArrayRef<marco::modeling::Range> dimensions,
    unsigned lhsVariable, bool lhsOutside,
    llvm::ArrayRef<mlir::AffineExpr> lhsIndices, unsigned rhsVariable,
    bool rhsOutside, llvm::ArrayRef<mlir::AffineExpr> rhsIndices) {
  marco::modeling::IndexSet equationIndices;

  for (const marco::modeling::MultidimensionalRange &box : connectBoxes) {
    equationIndices += appendDimensions(box, numOfBoxDims, dimensions);
  }

  if (equationIndices.empty()) {
    return mlir::success();
  }

  mlir::MLIRContext *context = connectOp.getContext();
  unsigned numOfDims = std::max<size_t>(numOfBoxDims + dimensions.size(), 1);

  auto buildAccess = [&](llvm::ArrayRef<mlir::AffineExpr> indices) {
    llvm::SmallVector<mlir::AffineExpr> results(indices);

    if (results.empty()) {
      results.push_back(mlir::getAffineConstantExpr(0, context));
    }

    return marco::modeling::AccessFunction::build(
        mlir::AffineMap::get(numOfDims, 0, results, context));
  };

  std::optional<VertexId> lhs = getVertex(state, lhsVariable, lhsOutside);
  std::optional<VertexId> rhs = getVertex(state, rhsVariable, rhsOutside);

  Edge edge;
  edge.equationIndices = std::move(equationIndices);
  edge.lhsAccess = buildAccess(lhsIndices);
  edge.rhsAccess = buildAccess(rhsIndices);

  // Check that the connected elements exist.
  for (auto [vertex, accessFunction] :
       {std::make_pair(lhs, edge.lhsAccess.get()),
        std::make_pair(rhs, edge.rhsAccess.get())}) {
    if (!vertex || !isAccessWithin(*accessFunction, edge.equationIndices,
                                   state.graph.getVertex(*vertex).indices)) {
      return mlir::emitError(connectOp.getLoc(),
                             "the indices of the connectors are out of "
                             "bounds");
    }
  }

  for (auto [vertex, accessFunction] :
       {std::make_pair(*lhs, edge.lhsAccess.get()),
        std::make_pair(*rhs, edge.rhsAccess.get())}) {
    if (state.graph.getVertex(vertex).outside) {
      state.reachedIndices[vertex] +=
          getImage(*accessFunction, edge.equationIndices);
    }
  }

  edge.lhs = *lhs;
  edge.rhs = *rhs;
  state.graph.addEdge(std::move(edge));
  return mlir::success();
}

mlir::LogicalResult
ConnectionExpansionPass::processConnect(ExpansionState &state,
                                        ConnectOp connectOp) {
  // The enclosing for-equations, outermost first.
  llvm::SmallVector<ForEquationOp> loops;

  for (mlir::Operation *parentOp = connectOp->getParentOp();
       !mlir::isa<EquationSectionOp>(parentOp);
       parentOp = parentOp->getParentOp()) {
    auto forEquationOp = mlir::dyn_cast<ForEquationOp>(parentOp);

    if (!forEquationOp) {
      return mlir::emitError(connectOp.getLoc(),
                             "connect-equations can only be nested in "
                             "for-equations after the instantiation");
    }

    loops.push_back(forEquationOp);
  }

  std::reverse(loops.begin(), loops.end());

  // The iterators of the for-equations are the first dimensions of the
  // equation indices.
  ExpressionInterpreter interpreter;
  llvm::SmallVector<mlir::Value> iterators;
  EquationBoxes loopBoxes;

  if (mlir::failed(getLoopIndices(loops, loopBoxes))) {
    return mlir::failure();
  }

  for (ForEquationOp loop : loops) {
    iterators.push_back(loop.getInductionVariable());
  }

  auto yieldOp =
      mlir::cast<YieldOp>(connectOp.getBodyRegion().front().getTerminator());

  bool outside[2] = {connectOp.getLhsOutside(), connectOp.getRhsOutside()};
  ConnectorAccess sides[2];

  for (size_t side = 0; side < 2; ++side) {
    if (mlir::failed(resolveConnector(state.modelOp, connectOp,
                                      yieldOp.getValues()[side], iterators,
                                      interpreter, nullptr, sides[side]))) {
      return mlir::failure();
    }
  }

  // The boxes of the iterators, each followed by the sliced dimensions of
  // the connectors.
  EquationBoxes connectBoxes;

  auto addConnectBoxes =
      [&](llvm::ArrayRef<marco::modeling::MultidimensionalRange> boxes,
          const ConnectorAccess &lhsAccess,
          const ConnectorAccess &rhsAccess) -> mlir::LogicalResult {
    // The dimensions not selected by scalar indices are matched in order.
    if (lhsAccess.sliceSizes != rhsAccess.sliceSizes) {
      return mlir::emitError(connectOp.getLoc(),
                             "the connectors have different sizes");
    }

    // Nothing is connected if a slice is empty.
    llvm::SmallVector<marco::modeling::Range, 3> slices;

    for (int64_t size : lhsAccess.sliceSizes) {
      if (size <= 0) {
        return mlir::success();
      }

      slices.emplace_back(0, size);
    }

    for (const marco::modeling::MultidimensionalRange &box : boxes) {
      connectBoxes.push_back(appendDimensions(box, loops.size(), slices));
    }

    return mlir::success();
  };

  if (!sides[0].hasDependentSizes && !sides[1].hasDependentSizes) {
    if (mlir::failed(addConnectBoxes(loopBoxes, sides[0], sides[1]))) {
      return mlir::failure();
    }
  } else {
    // The sizes of the slices are computed for each combination of values
    // of the iterators, which are enumerated.
    // TODO: keep compact, e.g. by representing the sizes symbolically in
    // terms of the iterators.
    auto result = enumerateIterators(
        loops, loops.size(),
        [&](ExpressionInterpreter &iteratorsInterpreter,
            llvm::ArrayRef<DimensionRanges> point) -> mlir::LogicalResult {
          ConnectorAccess pointSides[2];

          for (size_t side = 0; side < 2; ++side) {
            if (mlir::failed(resolveConnector(
                    state.modelOp, connectOp, yieldOp.getValues()[side],
                    iterators, interpreter, &iteratorsInterpreter,
                    pointSides[side]))) {
              return mlir::failure();
            }
          }

          EquationBoxes pointBoxes;
          addCombinations(point, pointBoxes);
          return addConnectBoxes(pointBoxes, pointSides[0], pointSides[1]);
        });

    if (mlir::failed(result)) {
      return mlir::failure();
    }
  }

  size_t numOfSlicedDims = sides[0].sliceSizes.size();
  const ConnectorAccess &lhs = sides[0];
  const ConnectorAccess &rhs = sides[1];

  // The leaves of the first connector are copied, as getting the ones of the
  // second connector may reallocate the map containing them.
  llvm::SmallVector<Leaf> lhsLeaves(getLeaves(state, lhs.op));
  llvm::ArrayRef<Leaf> rhsLeaves = getLeaves(state, rhs.op);

  if (lhsLeaves.size() != rhsLeaves.size()) {
    return mlir::emitError(connectOp.getLoc(), "the connectors have different "
                                               "structures");
  }

  for (const Leaf &lhsLeaf : lhsLeaves) {
    const Leaf *rhsLeaf = llvm::find_if(rhsLeaves, [&](const Leaf &leaf) {
      return leaf.relativePath == lhsLeaf.relativePath;
    });

    if (rhsLeaf == rhsLeaves.end()) {
      return mlir::emitError(connectOp.getLoc(), "the connector element '")
             << lhsLeaf.relativePath << "' is missing in the other connector";
    }

    const Variable &lhsVariable = state.variables[lhsLeaf.variable];
    const Variable &rhsVariable = state.variables[rhsLeaf->variable];

    auto lhsKind = lhsVariable.op.getConnectorKind();
    auto rhsKind = rhsVariable.op.getConnectorKind();

    if (lhsKind != rhsKind) {
      return mlir::emitError(connectOp.getLoc(), "the connector element '")
             << lhsLeaf.relativePath
             << "' has different prefixes in the two connectors";
    }

    llvm::ArrayRef<int64_t> lhsRelativeShape =
        llvm::ArrayRef(lhsVariable.shape).drop_front(lhsLeaf.numPrefixDims);

    llvm::ArrayRef<int64_t> rhsRelativeShape =
        llvm::ArrayRef(rhsVariable.shape).drop_front(rhsLeaf->numPrefixDims);

    if (lhsRelativeShape != rhsRelativeShape) {
      return mlir::emitError(connectOp.getLoc(), "the connector element '")
             << lhsLeaf.relativePath
             << "' has different dimensions in the two connectors";
    }

    // Constants and parameters are not part of the connection sets.
    if (auto variability = lhsVariable.op.getVariability();
        variability && *variability != Variability::discrete) {
      continue;
    }

    // Stream variables are handled by the stream operators.
    if (lhsKind == ConnectorKind::stream) {
      continue;
    }

    // Each dimension of the primitive variables within the connectors is a
    // further dimension of the equations.
    llvm::SmallVector<marco::modeling::Range, 3> dimensions;
    bool hasElements = true;
    llvm::SmallVector<mlir::AffineExpr> lhsIndices(lhs.indices);
    llvm::SmallVector<mlir::AffineExpr> rhsIndices(rhs.indices);

    for (int64_t size : lhsRelativeShape) {
      mlir::AffineExpr dimension = mlir::getAffineDimExpr(
          loops.size() + numOfSlicedDims + dimensions.size(),
          connectOp.getContext());

      lhsIndices.push_back(dimension);
      rhsIndices.push_back(dimension);

      if (size <= 0) {
        hasElements = false;
        break;
      }

      dimensions.emplace_back(0, size);
    }

    if (!hasElements) {
      continue;
    }

    if (mlir::failed(addEdge(state, connectOp, connectBoxes,
                             loops.size() + numOfSlicedDims, dimensions,
                             lhsLeaf.variable, outside[0], lhsIndices,
                             rhsLeaf->variable, outside[1], rhsIndices))) {
      return mlir::failure();
    }
  }

  return mlir::success();
}

mlir::Value
ConnectionExpansionPass::emitReference(llvm::ArrayRef<Variable> variables,
                                       mlir::OpBuilder &builder,
                                       mlir::Location loc, unsigned variableId,
                                       llvm::ArrayRef<mlir::Value> indices) {
  const Variable &variable = variables[variableId];
  mlir::Value value;

  for (auto [op, rank] : llvm::zip_equal(variable.path, variable.ranks)) {
    mlir::Type type = getOpType(op);

    if (!value) {
      value = builder.create<RefOp>(loc, type, getComponentName(op));
    } else {
      value = builder.create<MemberOp>(loc, type, value, getComponentName(op));
    }

    if (rank != 0) {
      value = builder.create<SubscriptOp>(loc, mlir::getElementTypeOrSelf(type),
                                          value, indices.take_front(rank));
      indices = indices.drop_front(rank);
    }
  }

  return value;
}

/// Emit an affine expression of the iterators.
static mlir::Value emitAffineExpr(mlir::OpBuilder &builder, mlir::Location loc,
                                  mlir::AffineExpr expr,
                                  llvm::ArrayRef<mlir::Value> iterators) {
  mlir::MLIRContext *context = builder.getContext();

  if (auto constantExpr = mlir::dyn_cast<mlir::AffineConstantExpr>(expr)) {
    return builder.create<ConstantOp>(
        loc, IntegerAttr::get(context, constantExpr.getValue()));
  }

  if (auto dimExpr = mlir::dyn_cast<mlir::AffineDimExpr>(expr)) {
    return iterators[dimExpr.getPosition()];
  }

  auto binaryExpr = mlir::cast<mlir::AffineBinaryOpExpr>(expr);
  mlir::Value lhs =
      emitAffineExpr(builder, loc, binaryExpr.getLHS(), iterators);
  mlir::Value rhs =
      emitAffineExpr(builder, loc, binaryExpr.getRHS(), iterators);

  if (expr.getKind() == mlir::AffineExprKind::Add) {
    return builder.create<AddOp>(loc, lhs, rhs);
  }

  if (expr.getKind() == mlir::AffineExprKind::Mul) {
    return builder.create<MulOp>(loc, lhs, rhs);
  }

  llvm_unreachable("unexpected affine expression");
}

/// Emit the sum of some values as a balanced tree of additions, as the
/// expressions are visited recursively and their number may be high.
static mlir::Value emitBalancedSum(mlir::OpBuilder &builder, mlir::Location loc,
                                   llvm::SmallVector<mlir::Value> values) {
  assert(!values.empty() && "Sum without values");

  while (values.size() > 1) {
    size_t numOfSums = 0;

    for (size_t i = 0, e = values.size(); i < e; i += 2) {
      values[numOfSums++] =
          i + 1 < e
              ? builder.create<AddOp>(loc, values[i], values[i + 1]).getResult()
              : values[i];
    }

    values.resize(numOfSums);
  }

  return values.front();
}

llvm::SmallVector<mlir::Value> ConnectionExpansionPass::emitIndices(
    ExpansionState &state, mlir::OpBuilder &builder, mlir::Location loc,
    VertexId vertex, const marco::modeling::AccessFunction &accessFunction,
    llvm::ArrayRef<mlir::AffineExpr> replacements,
    llvm::ArrayRef<mlir::Value> iterators) {
  llvm::SmallVector<mlir::Value> indices;

  // Scalar variables have the single index 0, which is not emitted.
  if (state.variables[state.graph.getVertex(vertex).variable].shape.empty()) {
    return indices;
  }

  mlir::AffineMap map = mlir::simplifyAffineMap(
      accessFunction.getAffineMap().replaceDimsAndSymbols(replacements, {},
                                                          iterators.size(), 0));

  for (mlir::AffineExpr result : map.getResults()) {
    indices.push_back(emitAffineExpr(builder, loc, result, iterators));
  }

  return indices;
}

/// Emit the equations of a family for each range of its indices, within
/// for-equations iterating on the dimensions spanning multiple indices. The
/// callback emits the sides of an equation, given the replacements of the
/// dimensions of the indices (constants for the dimensions of a single
/// index, and the iterators for the other ones) and the iterators.
static void emitFamily(mlir::OpBuilder &builder, mlir::Location loc,
                       const marco::modeling::IndexSet &indices,
                       llvm::function_ref<void(llvm::ArrayRef<mlir::AffineExpr>,
                                               llvm::ArrayRef<mlir::Value>)>
                           emitSides) {
  mlir::MLIRContext *context = builder.getContext();
  llvm::SmallVector<marco::modeling::MultidimensionalRange> ranges;

  // Compacting the ranges takes a time quadratic in their number. The sets
  // with many ranges come from the elements processed point by point, and
  // are emitted as they are.
  // TODO: compact them once ranges with a step are supported.
  if (std::distance(indices.rangesBegin(), indices.rangesEnd()) <= 64) {
    indices.getCompactRanges(ranges);
  } else {
    ranges.append(indices.rangesBegin(), indices.rangesEnd());
  }

  for (const marco::modeling::MultidimensionalRange &range : ranges) {
    mlir::OpBuilder::InsertionGuard guard(builder);
    llvm::SmallVector<mlir::AffineExpr> replacements;
    llvm::SmallVector<mlir::Value> iterators;

    for (unsigned i = 0, e = range.rank(); i < e; ++i) {
      const marco::modeling::Range &dimension = range[i];

      if (dimension.size() == 1) {
        replacements.push_back(
            mlir::getAffineConstantExpr(dimension.getBegin(), context));

        continue;
      }

      auto forEquationOp = builder.create<ForEquationOp>(loc);
      builder.createBlock(&forEquationOp.getRangeRegion());

      auto from = builder.create<ConstantOp>(
          loc, IntegerAttr::get(context, dimension.getBegin()));

      auto to = builder.create<ConstantOp>(
          loc, IntegerAttr::get(context, dimension.getEnd() - 1));

      auto rangeOp = builder.create<RangeOp>(
          loc,
          mlir::RankedTensorType::get({static_cast<int64_t>(dimension.size())},
                                      IntegerType::get(context)),
          from, to, mlir::Value());

      builder.create<YieldOp>(loc, rangeOp.getResult());

      mlir::Block *body = builder.createBlock(
          &forEquationOp.getBodyRegion(), {}, IntegerType::get(context), loc);

      replacements.push_back(mlir::getAffineDimExpr(iterators.size(), context));

      iterators.push_back(body->getArgument(0));
    }

    auto equationOp = builder.create<EquationOp>(loc);
    builder.createBlock(&equationOp.getBodyRegion());
    emitSides(replacements, iterators);
  }
}

void ConnectionExpansionPass::emitEquations(
    ExpansionState &state, const ConnectionEquations &equations) {
  mlir::MLIRContext *context = state.modelOp.getContext();
  mlir::Location loc = state.modelOp.getLoc();

  // Flow families whose roots are outside elements not reached by any
  // connect-equation are not emitted: such elements don't belong to any
  // connection set.
  llvm::SmallVector<marco::modeling::IndexSet> flowIndices;
  bool hasEquations = !equations.potentials.empty();

  for (const FlowFamily &family : equations.flows) {
    marco::modeling::IndexSet &indices =
        flowIndices.emplace_back(family.rootIndices);

    if (state.graph.getVertex(family.root).outside) {
      indices = indices.intersect(state.reachedIndices.lookup(family.root));
    }

    hasEquations |= !indices.empty();
  }

  if (!hasEquations) {
    return;
  }

  mlir::OpBuilder builder(context);
  builder.setInsertionPointToEnd(state.modelOp.getBody());
  auto sectionOp = builder.create<EquationSectionOp>(loc, false);
  builder.createBlock(&sectionOp.getBodyRegion());

  // Equalities of the potential variables.
  for (const PotentialFamily &family : equations.potentials) {
    auto identity = getIdentity(context, family.indices.rank());

    emitFamily(builder, loc, family.indices,
               [&](llvm::ArrayRef<mlir::AffineExpr> replacements,
                   llvm::ArrayRef<mlir::Value> iterators) {
                 mlir::Value lhs = emitReference(
                     state.variables, builder, loc,
                     state.graph.getVertex(family.vertex).variable,
                     emitIndices(state, builder, loc, family.vertex, *identity,
                                 replacements, iterators));

                 mlir::Value rhs = emitReference(
                     state.variables, builder, loc,
                     state.graph.getVertex(family.root).variable,
                     emitIndices(state, builder, loc, family.root,
                                 *family.toRoot, replacements, iterators));

                 mlir::Value lhsSide = builder.create<EquationSideOp>(loc, lhs);
                 mlir::Value rhsSide = builder.create<EquationSideOp>(loc, rhs);
                 builder.create<EquationSidesOp>(loc, lhsSide, rhsSide);
               });
  }

  // Zero-sum equations of the flow variables, with inside connectors taken
  // positively and outside connectors negatively.
  for (size_t i = 0, e = equations.flows.size(); i < e; ++i) {
    const FlowFamily &family = equations.flows[i];
    const marco::modeling::IndexSet &indices = flowIndices[i];

    if (indices.empty()) {
      continue;
    }

    emitFamily(
        builder, loc, indices,
        [&](llvm::ArrayRef<mlir::AffineExpr> replacements,
            llvm::ArrayRef<mlir::Value> iterators) {
          mlir::Value sum;

          auto addTerm = [&](mlir::Value term, VertexId vertex) {
            bool isOutside = state.graph.getVertex(vertex).outside;

            if (!sum) {
              sum = isOutside ? builder.create<NegateOp>(loc, term).getResult()
                              : term;
            } else if (isOutside) {
              sum = builder.create<SubOp>(loc, sum, term);
            } else {
              sum = builder.create<AddOp>(loc, sum, term);
            }
          };

          for (const FlowTerm &term : family.terms) {
            addTerm(emitReference(state.variables, builder, loc,
                                  state.graph.getVertex(term.vertex).variable,
                                  emitIndices(state, builder, loc, term.vertex,
                                              *term.fromRoot, replacements,
                                              iterators)),
                    term.vertex);
          }

          // TODO: emit reductions once the matching can solve an equation
          // for an element within a sum over an array.
          for (const FlowReduction &reduction : family.reductions) {
            llvm::SmallVector<mlir::Value> elements;

            for (marco::modeling::Point point : reduction.iterators) {
              // The iterators of the reduction follow the root indices.
              llvm::SmallVector<mlir::AffineExpr> elementReplacements(
                  replacements);

              for (int64_t index : point) {
                elementReplacements.push_back(
                    mlir::getAffineConstantExpr(index, context));
              }

              elements.push_back(emitReference(
                  state.variables, builder, loc,
                  state.graph.getVertex(reduction.vertex).variable,
                  emitIndices(state, builder, loc, reduction.vertex,
                              *reduction.access, elementReplacements,
                              iterators)));
            }

            addTerm(emitBalancedSum(builder, loc, std::move(elements)),
                    reduction.vertex);
          }

          mlir::Type type = sum.getType();
          mlir::Value zero = builder.create<ConstantOp>(
              loc, mlir::cast<mlir::TypedAttr>(getNumericAttr(type, 0)));

          mlir::Value lhsSide = builder.create<EquationSideOp>(loc, sum);
          mlir::Value rhsSide = builder.create<EquationSideOp>(loc, zero);
          builder.create<EquationSidesOp>(loc, lhsSide, rhsSide);
        });
  }
}

mlir::LogicalResult ConnectionExpansionPass::processModelOp(ModelOp modelOp) {
  ExpansionState state(modelOp);
  mlir::IRRewriter rewriter(modelOp.getContext());
  llvm::SmallVector<mlir::Operation *> path;
  collectVariables(state, modelOp, path);

  // Each primitive flow variable is part of a connection set as inside
  // element, so that it is set to zero if not connected.
  for (auto [id, variable] : llvm::enumerate(state.variables)) {
    if (variable.op.getConnectorKind() == ConnectorKind::flow) {
      getVertex(state, id, false);
    }
  }

  llvm::SmallVector<ConnectOp> connectOps;
  modelOp.walk([&](ConnectOp connectOp) { connectOps.push_back(connectOp); });

  // Class definitions and instantiated models share the same operation, but
  // only the former contain elements.
  if (!connectOps.empty() &&
      llvm::any_of(*modelOp.getBody(), [](mlir::Operation &op) {
        return mlir::isa<ComponentOp, ExtendsOp, ClassInterface>(op);
      })) {
    return mlir::emitError(modelOp.getLoc(),
                           "the model must be instantiated before "
                           "expanding its connections");
  }

  for (ConnectOp connectOp : connectOps) {
    if (mlir::failed(processConnect(state, connectOp))) {
      return mlir::failure();
    }
  }

  state.graph.computeRepresentatives();
  emitEquations(state, computeEquations(state.graph));

  for (ConnectOp connectOp : connectOps) {
    rewriter.eraseOp(connectOp);
  }

  // Remove the for-equations left empty.
  bool changed = true;

  while (changed) {
    changed = false;

    modelOp.walk([&](ForEquationOp forEquationOp) {
      if (forEquationOp.getBodyRegion().front().empty()) {
        rewriter.eraseOp(forEquationOp);
        changed = true;
      }
    });
  }

  return mlir::success();
}

void ConnectionExpansionPass::runOnOperation() {
  for (ModelOp modelOp : getOperation().getOps<ModelOp>()) {
    if (mlir::failed(processModelOp(modelOp))) {
      return signalPassFailure();
    }
  }
}
} // namespace
