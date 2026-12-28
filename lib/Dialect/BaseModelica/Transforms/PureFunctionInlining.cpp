#include "marco/Dialect/BaseModelica/Transforms/PureFunctionInlining.h"
#include "marco/Dialect/BaseModelica/IR/DefaultValuesDependencyGraph.h"
#include "marco/Dialect/BaseModelica/IR/Dialect.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "llvm/ADT/GraphTraits.h"
#include "llvm/ADT/SCCIterator.h"
#include <set>

namespace mlir::bmodelica {
#define GEN_PASS_DEF_PUREFUNCTIONINLININGPASS
#include "marco/Dialect/BaseModelica/Transforms/Passes.h.inc"
} // namespace mlir::bmodelica

using namespace ::mlir::bmodelica;

namespace {
class CallGraph {
public:
  /// A node of the graph.
  struct Node {
    Node() : graph(nullptr), op(nullptr), index(0) {}

    Node(const CallGraph *graph, mlir::Operation *op, size_t index = 0)
        : graph(graph), op(op), index(index) {}

    bool operator==(const Node &other) const {
      return graph == other.graph && op == other.op;
    }

    bool operator!=(const Node &other) const {
      return graph != other.graph || op != other.op;
    }

    /// Order the nodes according to their insertion index.
    bool operator<(const Node &other) const { return index < other.index; }

    const CallGraph *graph;
    mlir::Operation *op;

    /// Position of the node in the graph, following the insertion order of
    /// the functions.
    size_t index;
  };

  CallGraph() {
    // Entry node, which is connected to every other node.
    nodes.emplace_back(this, nullptr, 0);

    // Ensure that the set of children for the entry node exists, even in
    // case of no other nodes.
    arcs[getEntryNode().op] = {};
  }

  ~CallGraph() = default;

  void addNode(FunctionOp functionOp) {
    assert(functionOp != nullptr);
    Node node(this, functionOp.getOperation(), nodes.size());
    nodes.push_back(node);
    nodesByOp[functionOp.getOperation()] = node;

    // Ensure that the set of children for the node exists.
    arcs[node.op] = {};

    // Connect the entry node.
    arcs[getEntryNode().op].insert(node);
  }

  bool hasNode(FunctionOp functionOp) const {
    assert(functionOp != nullptr);
    return nodesByOp.find(functionOp.getOperation()) != nodesByOp.end();
  }

  void addEdge(FunctionOp caller, FunctionOp callee) {
    assert(caller != nullptr);
    assert(callee != nullptr);
    assert(arcs.find(caller.getOperation()) != arcs.end());
    assert(nodesByOp.find(callee.getOperation()) != nodesByOp.end());
    arcs[caller.getOperation()].insert(nodesByOp[callee.getOperation()]);
  }

  /// Get the number of nodes.
  /// Note that nodes consists in the inserted operations together with the
  /// entry node.
  size_t getNumOfNodes() const { return nodes.size(); }

  /// Get the entry node of the graph.
  const Node &getEntryNode() const { return nodes[0]; }

  /// @name Iterators for the children of a node
  /// {

  std::set<Node>::const_iterator childrenBegin(Node node) const {
    auto it = arcs.find(node.op);
    assert(it != arcs.end());
    const auto &children = it->second;
    return children.begin();
  }

  std::set<Node>::const_iterator childrenEnd(Node node) const {
    auto it = arcs.find(node.op);
    assert(it != arcs.end());
    const auto &children = it->second;
    return children.end();
  }

  /// }
  /// @name Iterators for the nodes
  /// {

  llvm::SmallVector<Node>::const_iterator nodesBegin() const {
    return nodes.begin();
  }

  llvm::SmallVector<Node>::const_iterator nodesEnd() const {
    return nodes.end();
  }

  /// }

  /// Get the functions that can be inlined, that is the ones not involved in
  /// recursions. The callees come before their callers.
  llvm::SmallVector<FunctionOp> getInlinableFunctions() const;

private:
  llvm::DenseMap<mlir::Operation *, std::set<Node>> arcs;
  llvm::SmallVector<Node> nodes;
  llvm::DenseMap<mlir::Operation *, Node> nodesByOp;
};
} // namespace

namespace llvm {
template <>
struct DenseMapInfo<::CallGraph::Node> {
  static ::CallGraph::Node getEmptyKey() {
    return {llvm::DenseMapInfo<::CallGraph *>::getEmptyKey(),
            llvm::DenseMapInfo<mlir::Operation *>::getEmptyKey()};
  }

  static ::CallGraph::Node getTombstoneKey() {
    return {llvm::DenseMapInfo<::CallGraph *>::getTombstoneKey(),
            llvm::DenseMapInfo<mlir::Operation *>::getTombstoneKey()};
  }

  static unsigned getHashValue(const ::CallGraph::Node &val) {
    return std::hash<mlir::Operation *>{}(val.op);
  }

  static bool isEqual(const ::CallGraph::Node &lhs,
                      const ::CallGraph::Node &rhs) {
    return lhs.graph == rhs.graph && lhs.op == rhs.op;
  }
};

template <>
struct GraphTraits<const ::CallGraph *> {
  using GraphType = const ::CallGraph *;
  using NodeRef = ::CallGraph::Node;

  using ChildIteratorType = std::set<::CallGraph::Node>::const_iterator;

  static NodeRef getEntryNode(const GraphType &graph) {
    return graph->getEntryNode();
  }

  static ChildIteratorType child_begin(NodeRef node) {
    return node.graph->childrenBegin(node);
  }

  static ChildIteratorType child_end(NodeRef node) {
    return node.graph->childrenEnd(node);
  }

  using nodes_iterator = llvm::SmallVector<NodeRef>::const_iterator;

  static nodes_iterator nodes_begin(GraphType *graph) {
    return (*graph)->nodesBegin();
  }

  static nodes_iterator nodes_end(GraphType *graph) {
    return (*graph)->nodesEnd();
  }

  // There is no need for a dedicated class for the arcs.
  using EdgeRef = ::CallGraph::Node;

  using ChildEdgeIteratorType = std::set<::CallGraph::Node>::const_iterator;

  static ChildEdgeIteratorType child_edge_begin(NodeRef node) {
    return node.graph->childrenBegin(node);
  }

  static ChildEdgeIteratorType child_edge_end(NodeRef node) {
    return node.graph->childrenEnd(node);
  }

  static NodeRef edge_dest(EdgeRef edge) { return edge; }

  static unsigned int size(GraphType *graph) {
    return (*graph)->getNumOfNodes();
  }
};
} // namespace llvm

llvm::SmallVector<FunctionOp> CallGraph::getInlinableFunctions() const {
  llvm::SmallVector<FunctionOp> result;

  auto beginIt = llvm::scc_begin(this);
  auto endIt = llvm::scc_end(this);

  for (auto it = beginIt; it != endIt; ++it) {
    if (it.hasCycle()) {
      continue;
    }

    for (const Node &node : *it) {
      if (node != getEntryNode()) {
        result.push_back(mlir::cast<FunctionOp>(node.op));
      }
    }
  }

  return result;
}

static bool canBeInlined(FunctionOp functionOp) {
  // The function must be explicitly marked as inlinable.
  if (!functionOp.shouldBeInlined()) {
    return false;
  }

  // Check that there is exactly one algorithm section.
  if (auto algorithmOps = functionOp.getOps<AlgorithmOp>();
      std::distance(algorithmOps.begin(), algorithmOps.end()) != 1) {
    return false;
  }

  // Check that operations inside the algorithm section have no regions with
  // side effects.
  llvm::SmallVector<mlir::Operation *> nestedOps;

  for (AlgorithmOp algorithmOp : functionOp.getOps<AlgorithmOp>()) {
    for (auto &nestedOp : algorithmOp.getOps()) {
      for (auto &nestedRegion : nestedOp.getRegions()) {
        for (auto &nestedRegionOp : nestedRegion.getOps()) {
          nestedOps.push_back(&nestedRegionOp);
        }
      }
    }
  }

  while (!nestedOps.empty()) {
    mlir::Operation *nestedOp = nestedOps.pop_back_val();

    if (mlir::isa<VariableSetOp, VariableComponentSetOp>(nestedOp)) {
      return false;
    }

    for (auto &nestedRegion : nestedOp->getRegions()) {
      for (auto &nestedRegionOp : nestedRegion.getOps()) {
        nestedOps.push_back(&nestedRegionOp);
      }
    }
  }

  return true;
}

namespace {
class DefaultOpComputationOrderings {
public:
  llvm::ArrayRef<VariableOp> get(FunctionOp functionOp) const {
    auto it = orderings.find(functionOp);

    // If the assertion doesn't hold, then verification is wrong.
    assert(it != orderings.end());

    return it->getSecond();
  }

  void set(FunctionOp functionOp, llvm::ArrayRef<VariableOp> variablesOrder) {
    for (VariableOp variableOp : variablesOrder) {
      orderings[functionOp].push_back(variableOp);
    }
  }

private:
  llvm::DenseMap<FunctionOp, llvm::SmallVector<VariableOp, 3>> orderings;
};
} // namespace

namespace {
class PureFunctionInliningPass
    : public mlir::bmodelica::impl::PureFunctionInliningPassBase<
          PureFunctionInliningPass> {
public:
  using PureFunctionInliningPassBase::PureFunctionInliningPassBase;

  void runOnOperation() override;

private:
  void collectGraphNodes(CallGraph &callGraph,
                         DefaultOpComputationOrderings &orderings,
                         mlir::Operation *op) const;

  void collectGraphEdges(CallGraph &callGraph,
                         mlir::SymbolTableCollection &symbolTable,
                         mlir::ModuleOp moduleOp, mlir::Operation *op) const;

  void inlineFunction(CallOp callOp, mlir::ModuleOp moduleOp,
                      mlir::SymbolTableCollection &symbolTables,
                      const DefaultOpComputationOrderings &orderings);
};
} // namespace

void PureFunctionInliningPass::runOnOperation() {
  mlir::ModuleOp moduleOp = getOperation();
  mlir::SymbolTableCollection symbolTables;

  CallGraph callGraph;
  DefaultOpComputationOrderings orderings;

  collectGraphNodes(callGraph, orderings, moduleOp);
  collectGraphEdges(callGraph, symbolTables, moduleOp, moduleOp);

  auto inlinableFunctions = callGraph.getInlinableFunctions();

  if (inlinableFunctions.empty()) {
    // Nothing to do.
    return;
  }

  // The position of each inlinable function, with the callees coming first.
  llvm::DenseMap<FunctionOp, size_t> inliningOrder;

  for (auto [position, functionOp] : llvm::enumerate(inlinableFunctions)) {
    inliningOrder[functionOp] = position;
  }

  llvm::SmallVector<CallOp> inlinedCalls;

  moduleOp.walk([&](CallOp callOp) {
    auto functionOp =
        mlir::cast<FunctionOp>(callOp.getFunction(moduleOp, symbolTables));

    if (inliningOrder.contains(functionOp)) {
      inlinedCalls.push_back(callOp);
    }
  });

  // The calls within the body of an inlinable function are inlined before the
  // body itself gets copied into the callers, starting from the callees, so
  // that the copies don't contain calls to be inlined anymore. The other calls
  // come last.
  auto getCallerPosition = [&](CallOp callOp) {
    if (auto callerOp = callOp->getParentOfType<FunctionOp>()) {
      if (auto it = inliningOrder.find(callerOp); it != inliningOrder.end()) {
        return it->second;
      }
    }

    return inlinableFunctions.size();
  };

  llvm::stable_sort(inlinedCalls, [&](CallOp lhs, CallOp rhs) {
    return getCallerPosition(lhs) < getCallerPosition(rhs);
  });

  for (CallOp callOp : inlinedCalls) {
    inlineFunction(callOp, moduleOp, symbolTables, orderings);
  }
}

void PureFunctionInliningPass::collectGraphNodes(
    CallGraph &callGraph, DefaultOpComputationOrderings &orderings,
    mlir::Operation *op) const {
  if (auto functionOp = mlir::dyn_cast<FunctionOp>(op)) {
    if (canBeInlined(functionOp)) {
      callGraph.addNode(functionOp);

      llvm::StringMap<DefaultOp> defaultOps;

      for (DefaultOp defaultOp : functionOp.getDefaultValues()) {
        defaultOps[defaultOp.getVariable()] = defaultOp;
      }

      // All the variables, as also the default values of the non-input ones
      // may depend on the other variables.
      auto variables = llvm::to_vector<3>(functionOp.getVariables());

      DefaultValuesDependencyGraph defaultValuesGraph(defaultOps);
      defaultValuesGraph.addVariables(variables);
      defaultValuesGraph.discoverDependencies();

      // The dependencies come first in the post-order visit.
      orderings.set(functionOp, defaultValuesGraph.postOrder());
    }
  }

  for (auto &region : op->getRegions()) {
    for (auto &nested : region.getOps()) {
      collectGraphNodes(callGraph, orderings, &nested);
    }
  }
}

void PureFunctionInliningPass::collectGraphEdges(
    CallGraph &callGraph, mlir::SymbolTableCollection &symbolTable,
    mlir::ModuleOp moduleOp, mlir::Operation *op) const {
  if (auto functionOp = mlir::dyn_cast<FunctionOp>(op)) {
    if (callGraph.hasNode(functionOp)) {
      functionOp.walk([&](CallOp callOp) {
        auto callee =
            mlir::cast<FunctionOp>(callOp.getFunction(moduleOp, symbolTable));

        if (callGraph.hasNode(callee)) {
          callGraph.addEdge(functionOp, callee);
        }
      });
    }
  }

  for (auto &region : op->getRegions()) {
    for (auto &nested : region.getOps()) {
      collectGraphEdges(callGraph, symbolTable, moduleOp, &nested);
    }
  }
}

namespace {
void cloneBodyOp(mlir::OpBuilder &builder, mlir::IRMapping &mapping,
                 llvm::StringMap<mlir::Value> &varMapping,
                 mlir::Operation *op) {
  if (auto variableGetOp = mlir::dyn_cast<VariableGetOp>(op)) {
    mlir::Value &mappedValue = varMapping[variableGetOp.getVariable()];
    mapping.map(variableGetOp.getResult(), mappedValue);
    return;
  }

  if (auto variableSetOp = mlir::dyn_cast<VariableSetOp>(op)) {
    varMapping[variableSetOp.getVariable()] =
        mapping.lookup(variableSetOp.getValue());

    return;
  }

  mlir::Operation *clonedOp = builder.clone(*op, mapping);
  mapping.map(op->getResults(), clonedOp->getResults());
}
} // namespace

void PureFunctionInliningPass::inlineFunction(
    CallOp callOp, mlir::ModuleOp moduleOp,
    mlir::SymbolTableCollection &symbolTables,
    const DefaultOpComputationOrderings &orderings) {
  mlir::IRRewriter rewriter(callOp);

  auto callee =
      mlir::cast<FunctionOp>(callOp.getFunction(moduleOp, symbolTables));

  mlir::IRMapping mapping;
  llvm::StringMap<mlir::Value> varMapping;

  // Map the operations providing the default values for the variables.
  llvm::DenseMap<VariableOp, DefaultOp> defaultOps;

  for (DefaultOp defaultOp : callee.getDefaultValues()) {
    VariableOp variableOp = symbolTables.lookupSymbolIn<VariableOp>(
        callee, defaultOp.getVariableAttr());

    defaultOps[variableOp] = defaultOp;
  }

  // Map the call arguments to the function input variables.
  llvm::SmallVector<VariableOp, 3> inputVariables;

  for (VariableOp variableOp : callee.getVariables()) {
    if (variableOp.isInput()) {
      inputVariables.push_back(variableOp);
    }
  }

  assert(callOp.getArgs().size() <= inputVariables.size());

  for (const auto &callArg : llvm::enumerate(callOp.getArgs())) {
    VariableOp variableOp = inputVariables[callArg.index()];
    varMapping[variableOp.getSymName()] = callArg.value();
  }

  // Compute the default values, which may depend on the other variables.
  auto applyDefault = [&](VariableOp variableOp) {
    auto defaultOpIt = defaultOps.find(variableOp);

    if (defaultOpIt == defaultOps.end()) {
      return;
    }

    DefaultOp defaultOp = defaultOpIt->getSecond();

    for (auto &nestedOp : defaultOp.getOps()) {
      if (auto yieldOp = mlir::dyn_cast<YieldOp>(nestedOp)) {
        assert(yieldOp.getValues().size() == 1);

        varMapping[variableOp.getSymName()] =
            mapping.lookup(yieldOp.getValues()[0]);
      } else {
        cloneBodyOp(rewriter, mapping, varMapping, &nestedOp);
      }
    }
  };

  // The variables without arguments, in the order of their dependencies.
  for (VariableOp variableOp : orderings.get(callee)) {
    if (!varMapping.contains(variableOp.getSymName())) {
      applyDefault(variableOp);
    }
  }

  // Check that all the input variables have a value.
  assert(llvm::all_of(inputVariables, [&](VariableOp variableOp) {
    return varMapping.find(variableOp.getSymName()) != varMapping.end();
  }));

  // Clone the function body.
  for (AlgorithmOp algorithmOp : callee.getOps<AlgorithmOp>()) {
    for (auto &originalOp : algorithmOp.getOps()) {
      cloneBodyOp(rewriter, mapping, varMapping, &originalOp);
    }
  }

  // Determine the result values.
  llvm::SmallVector<VariableOp, 1> outputVariables;

  for (VariableOp variableOp : callee.getVariables()) {
    if (variableOp.isOutput()) {
      outputVariables.push_back(variableOp);
    }
  }

  assert(callOp.getResults().size() == outputVariables.size());
  llvm::SmallVector<mlir::Value, 1> newResults;

  for (VariableOp variableOp : outputVariables) {
    newResults.push_back(varMapping.lookup(variableOp.getSymName()));
  }

  // The values computed by the body may have more specific, or less specific,
  // types than the results of the call. The types of the equation sides have to
  // be kept consistent with the ones of their operands.
  llvm::SmallVector<EquationSideOp> equationSides;

  for (mlir::Operation *user : callOp->getUsers()) {
    if (auto equationSideOp = mlir::dyn_cast<EquationSideOp>(user)) {
      equationSides.push_back(equationSideOp);
    }
  }

  rewriter.replaceOp(callOp, newResults);

  for (EquationSideOp equationSideOp : equationSides) {
    rewriter.modifyOpInPlace(equationSideOp, [&]() {
      equationSideOp.getResult().setType(rewriter.getTupleType(
          llvm::to_vector(equationSideOp.getValues().getTypes())));
    });
  }
}

namespace mlir::bmodelica {
std::unique_ptr<mlir::Pass> createPureFunctionInliningPass() {
  return std::make_unique<PureFunctionInliningPass>();
}
} // namespace mlir::bmodelica
