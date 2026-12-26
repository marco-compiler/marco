#define DEBUG_TYPE "matching"

#include "marco/Dialect/BaseModelica/Transforms/Matching.h"
#include "marco/Dialect/BaseModelica/Analysis/VariableAccessAnalysis.h"
#include "marco/Dialect/BaseModelica/IR/Dialect.h"
#include "marco/Dialect/BaseModelica/Transforms/Modeling/Bridge.h"
#include "marco/Modeling/Matching.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "llvm/Support/Debug.h"

namespace mlir::bmodelica {
#define GEN_PASS_DEF_MATCHINGPASS
#include "marco/Dialect/BaseModelica/Transforms/Passes.h.inc"
} // namespace mlir::bmodelica

using namespace ::mlir::bmodelica;
using namespace ::mlir::bmodelica::bridge;

using MatchingGraph =
    ::marco::modeling::MatchingGraph<VariableBridge *, EquationBridge *>;

namespace {
/// Utility class to pack the matching graph with its underlying storage.
class MatchingGraphWrapper {
  MatchingGraph graph;
  std::shared_ptr<Storage> storage;

public:
  MatchingGraphWrapper(MatchingGraph graph, std::shared_ptr<Storage> storage)
      : graph(std::move(graph)), storage(std::move(storage)) {}

  MatchingGraph &operator*() { return graph; }

  const MatchingGraph &operator*() const { return graph; }

  MatchingGraph *operator->() { return &graph; }

  const MatchingGraph *operator->() const { return &graph; }

  Storage &getStorage() {
    assert(storage && "Storage not set");
    return *storage;
  }

  const Storage &getStorage() const {
    assert(storage && "Storage not set");
    return *storage;
  }
};
} // namespace

namespace {
class MatchingPass
    : public mlir::bmodelica::impl::MatchingPassBase<MatchingPass>,
      public VariableAccessAnalysis::AnalysisProvider {
public:
  using MatchingPassBase::MatchingPassBase;

  void runOnOperation() override;

  std::optional<std::reference_wrapper<VariableAccessAnalysis>>
  getCachedVariableAccessAnalysis(EquationTemplateOp op) override;

private:
  mlir::LogicalResult processModelOp(ModelOp modelOp);

  std::optional<std::reference_wrapper<VariableAccessAnalysis>>
  getVariableAccessAnalysis(EquationTemplateOp equationTemplate,
                            mlir::SymbolTableCollection &symbolTableCollection);

  mlir::LogicalResult
  match(mlir::IRRewriter &rewriter, ModelOp modelOp,
        llvm::ArrayRef<EquationInstanceOp> equations,
        mlir::SymbolTableCollection &symbolTable,
        llvm::function_ref<std::optional<IndexSet>(VariableOp)>
            matchableIndicesFn);

  std::optional<MatchingGraphWrapper>
  buildMatchingGraph(mlir::SymbolTableCollection &symbolTableCollection,
                     llvm::ArrayRef<VariableOp> variableOps,
                     llvm::ArrayRef<EquationInstanceOp> equationOps,
                     llvm::function_ref<std::optional<IndexSet>(VariableOp)>
                         matchableIndicesFn);
};
} // namespace

void MatchingPass::runOnOperation() {
  llvm::SmallVector<ModelOp, 1> modelOps;

  walkClasses(getOperation(), [&](mlir::Operation *op) {
    if (auto modelOp = mlir::dyn_cast<ModelOp>(op)) {
      modelOps.push_back(modelOp);
    }
  });

  auto runFn = [&](mlir::Operation *op) {
    auto modelOp = mlir::cast<ModelOp>(op);
    LLVM_DEBUG(llvm::dbgs() << "Input model:\n" << modelOp << "\n");

    if (mlir::failed(processModelOp(modelOp))) {
      return mlir::failure();
    }

    LLVM_DEBUG(llvm::dbgs() << "Output model:\n" << modelOp << "\n");
    return mlir::success();
  };

  if (mlir::failed(
          mlir::failableParallelForEach(&getContext(), modelOps, runFn))) {
    return signalPassFailure();
  }

  // Determine the analyses to be preserved.
  markAnalysesPreserved<DerivativesMap>();
}

std::optional<std::reference_wrapper<VariableAccessAnalysis>>
MatchingPass::getCachedVariableAccessAnalysis(EquationTemplateOp op) {
  mlir::ModuleOp moduleOp = getOperation();
  mlir::Operation *parentOp = op->getParentOp();
  llvm::SmallVector<mlir::Operation *> parentOps;

  while (parentOp != moduleOp) {
    parentOps.push_back(parentOp);
    parentOp = parentOp->getParentOp();
  }

  mlir::AnalysisManager analysisManager = getAnalysisManager();

  for (mlir::Operation *currentParentOp : llvm::reverse(parentOps)) {
    analysisManager = analysisManager.nest(currentParentOp);
  }

  return analysisManager.getCachedChildAnalysis<VariableAccessAnalysis>(op);
}

/// Check that the variable accesses of the equations can be computed, as the
/// graphs built on the equations rely on them.
static mlir::LogicalResult
verifyEquationAccesses(llvm::ArrayRef<EquationInstanceOp> equationOps,
                       mlir::SymbolTableCollection &symbolTableCollection) {
  for (EquationInstanceOp equationOp : equationOps) {
    llvm::SmallVector<VariableAccess> accesses;

    if (mlir::failed(equationOp.getAccesses(accesses, symbolTableCollection))) {
      // Not using emitOpError, which would attach the whole template as a
      // note.
      mlir::emitError(equationOp.getTemplate().getLoc())
          << "the variable accesses of the equation can't be computed";

      return mlir::failure();
    }
  }

  return mlir::success();
}

mlir::LogicalResult MatchingPass::processModelOp(ModelOp modelOp) {
  VariableAccessAnalysis::IRListener variableAccessListener(*this);
  mlir::IRRewriter rewriter(&getContext(), &variableAccessListener);

  // Collect the equations.
  llvm::SmallVector<EquationInstanceOp> initialEquations;
  llvm::SmallVector<EquationInstanceOp> mainEquations;
  modelOp.collectInitialEquations(initialEquations);
  modelOp.collectDynamicEquations(mainEquations);

  // The symbol table collection to be used for caching.
  mlir::SymbolTableCollection symbolTableCollection;

  if (mlir::failed(
          verifyEquationAccesses(initialEquations, symbolTableCollection)) ||
      mlir::failed(
          verifyEquationAccesses(mainEquations, symbolTableCollection))) {
    return mlir::failure();
  }

  // Get the derivatives map.
  const DerivativesMap &derivativesMap = modelOp.getProperties().derivativesMap;

  // Perform the matching on the 'initial conditions' model.
  if (!initialEquations.empty()) {
    auto matchableIndicesFn =
        [&](VariableOp variable) -> std::optional<IndexSet> {
      return variable.getIndices();
    };

    if (mlir::failed(match(rewriter, modelOp, initialEquations,
                           symbolTableCollection, matchableIndicesFn))) {
      mlir::emitError(modelOp.getLoc())
          << "Matching failed for the 'initial conditions' model";
      return mlir::failure();
    }
  }

  // Perform the matching on the 'main' model.
  if (!mainEquations.empty()) {
    auto matchableIndicesFn =
        [&](VariableOp variable) -> std::optional<IndexSet> {
      if (variable.isReadOnly()) {
        // Read-only variables are handled by initial equations.
        return std::nullopt;
      }

      IndexSet variableIndices = variable.getIndices();

      mlir::SymbolRefAttr variableName =
          mlir::SymbolRefAttr::get(variable.getSymNameAttr());

      if (auto derivedIndices =
              derivativesMap.getDerivedIndices(variableName)) {
        if (variable.getType().isScalar()) {
          return std::nullopt;
        }

        IndexSet result = variableIndices - derivedIndices->get();

        if (result.empty()) {
          return std::nullopt;
        }

        return result;
      }

      return variableIndices;
    };

    if (mlir::failed(match(rewriter, modelOp, mainEquations,
                           symbolTableCollection, matchableIndicesFn))) {
      mlir::emitError(modelOp.getLoc())
          << "Matching failed for the 'main' model";
      return mlir::failure();
    }
  }

  return mlir::success();
}

std::optional<std::reference_wrapper<VariableAccessAnalysis>>
MatchingPass::getVariableAccessAnalysis(
    EquationTemplateOp equationTemplate,
    mlir::SymbolTableCollection &symbolTableCollection) {
  mlir::ModuleOp moduleOp = getOperation();
  mlir::Operation *parentOp = equationTemplate->getParentOp();
  llvm::SmallVector<mlir::Operation *> parentOps;

  while (parentOp != moduleOp) {
    parentOps.push_back(parentOp);
    parentOp = parentOp->getParentOp();
  }

  mlir::AnalysisManager analysisManager = getAnalysisManager();

  for (mlir::Operation *op : llvm::reverse(parentOps)) {
    analysisManager = analysisManager.nest(op);
  }

  if (auto analysis =
          analysisManager.getCachedChildAnalysis<VariableAccessAnalysis>(
              equationTemplate)) {
    return *analysis;
  }

  auto &analysis = analysisManager.getChildAnalysis<VariableAccessAnalysis>(
      equationTemplate);

  if (mlir::failed(analysis.initialize(symbolTableCollection))) {
    return std::nullopt;
  }

  return std::reference_wrapper(analysis);
}

namespace {
void printMatchingGraph(const MatchingGraph &graph) {
  for (auto vertexDescriptor :
       llvm::make_range(graph.variablesBegin(), graph.variablesEnd())) {
    auto variable = graph.getVariable(vertexDescriptor);
    llvm::errs() << "Variable " << variable.getProperty()->getId() << "\n";
    llvm::errs() << "  - Indices: " << variable.getIndices() << "\n";
    llvm::errs() << "  - Matched indices: " << variable.getMatched() << "\n";
  }

  for (auto vertexDescriptor :
       llvm::make_range(graph.equationsBegin(), graph.equationsEnd())) {
    const auto &equation = graph.getEquation(vertexDescriptor);
    llvm::errs() << "Equation ";
    equation.getProperty()->getOp().printInline(llvm::errs());
    llvm::errs() << "\n";
    llvm::errs() << "  - Indices: " << equation.getIndices() << "\n";
    llvm::errs() << "  - Matched indices: " << equation.getMatched() << "\n";
  }
}
} // namespace

namespace {
/// Get the variable accessed by a value obtained by viewing a variable.
VariableGetOp getViewedVariable(mlir::Value value) {
  while (auto viewOp = value.getDefiningOp<TensorViewOp>()) {
    value = viewOp.getSource();
  }

  return value.getDefiningOp<VariableGetOp>();
}

/// Rewrite a reduction of the elements of a variable, one of which is the
/// matched one, so that the matched element is accessed on its own:
///   sum(x) -> x[k] + sum(x[remaining indices])
/// As the reduction doesn't depend on the order of the elements, the remaining
/// ones are reduced as slices of the variable, whatever the views of the
/// original operand. The equation instance is moved to a new template, as the
/// original one may be shared.
mlir::LogicalResult splitMatchedElementFromReduction(
    mlir::RewriterBase &rewriter, EquationInstanceOp equationOp,
    llvm::ArrayRef<VariableAccess> accesses, const IndexSet &equationIndices,
    mlir::SymbolRefAttr variable, const Point &element) {
  EquationTemplateOp templateOp = equationOp.getTemplate();

  for (const VariableAccess &access : accesses) {
    if (access.getVariable() != variable) {
      continue;
    }

    IndexSet accessed = access.getAccessFunction().map(equationIndices);

    if (!accessed.contains(element)) {
      continue;
    }

    mlir::Value operand = templateOp.getValueAtPath(access.getPath());

    if (!operand.hasOneUse() || !getViewedVariable(operand)) {
      continue;
    }

    auto reductionOp =
        mlir::dyn_cast<ReductionOpInterface>(*operand.user_begin());

    if (!reductionOp || reductionOp.getReducedTensor() != operand) {
      continue;
    }

    mlir::OpBuilder::InsertionGuard guard(rewriter);
    rewriter.setInsertionPointAfter(templateOp);

    auto clonedTemplateOp =
        mlir::cast<EquationTemplateOp>(rewriter.clone(*templateOp));

    mlir::Value clonedOperand =
        clonedTemplateOp.getValueAtPath(access.getPath());

    auto clonedReductionOp =
        mlir::cast<ReductionOpInterface>(*clonedOperand.user_begin());

    VariableGetOp variableGetOp = getViewedVariable(clonedOperand);
    mlir::Location loc = clonedReductionOp->getLoc();
    rewriter.setInsertionPoint(clonedReductionOp);

    auto getIndex = [&](int64_t value) -> mlir::Value {
      return rewriter.create<ConstantOp>(loc, rewriter.getIndexAttr(value));
    };

    llvm::SmallVector<mlir::Value> elementIndices;

    for (size_t i = 0, rank = element.rank(); i < rank; ++i) {
      elementIndices.push_back(getIndex(element[i]));
    }

    mlir::Value result = rewriter.create<TensorExtractOp>(
        loc, variableGetOp.getResult(), elementIndices);

    IndexSet remaining = accessed - IndexSet(MultidimensionalRange(element));

    auto rangeType =
        RangeType::get(rewriter.getContext(), rewriter.getIndexType());

    auto variableType =
        mlir::cast<mlir::TensorType>(variableGetOp.getResult().getType());

    for (const MultidimensionalRange &range :
         llvm::make_range(remaining.rangesBegin(), remaining.rangesEnd())) {
      llvm::SmallVector<mlir::Value> subscripts;
      llvm::SmallVector<int64_t> sliceShape;

      for (size_t i = 0, rank = range.rank(); i < rank; ++i) {
        if (range[i].size() == 1) {
          subscripts.push_back(getIndex(range[i].getBegin()));
        } else {
          // The ranges include both their bounds.
          subscripts.push_back(rewriter.create<ConstantOp>(
              loc, IntegerRangeAttr::get(rewriter.getContext(), rangeType,
                                         range[i].getBegin(),
                                         range[i].getEnd() - 1, 1)));

          sliceShape.push_back(range[i].size());
        }
      }

      mlir::Value term;

      if (!sliceShape.empty()) {
        mlir::Value slice = rewriter.create<TensorViewOp>(
            loc, variableType.clone(sliceShape), variableGetOp.getResult(),
            subscripts);

        term = clonedReductionOp.reduce(rewriter, loc, slice);
      } else {
        term = rewriter.create<TensorExtractOp>(loc, variableGetOp.getResult(),
                                                subscripts);
      }

      result = clonedReductionOp.combine(rewriter, loc, result, term);
    }

    rewriter.replaceOp(clonedReductionOp, result);

    // Erase the views of the original operand.
    for (mlir::Operation *op = clonedOperand.getDefiningOp();
         op && op != variableGetOp && op->use_empty();) {
      auto viewOp = mlir::cast<TensorViewOp>(op);
      mlir::Operation *sourceOp = viewOp.getSource().getDefiningOp();
      rewriter.eraseOp(viewOp);
      op = sourceOp;
    }

    rewriter.modifyOpInPlace(equationOp, [&]() {
      equationOp.getBaseMutable().assign(clonedTemplateOp.getResult());
    });

    return mlir::success();
  }

  return mlir::failure();
}
} // namespace

mlir::LogicalResult
MatchingPass::match(mlir::IRRewriter &rewriter, ModelOp modelOp,
                    llvm::ArrayRef<EquationInstanceOp> equations,
                    mlir::SymbolTableCollection &symbolTableCollection,
                    llvm::function_ref<std::optional<IndexSet>(VariableOp)>
                        matchableIndicesFn) {
  llvm::SmallVector<VariableOp> variables;
  modelOp.collectVariables(variables);

  auto optionalMatchingGraph = buildMatchingGraph(
      symbolTableCollection, variables, equations, matchableIndicesFn);

  if (!optionalMatchingGraph) {
    return mlir::failure();
  }

  auto &matchingGraph = *optionalMatchingGraph;

  auto numberOfScalarEquations = matchingGraph->getNumberOfScalarEquations();
  auto numberOfScalarVariables = matchingGraph->getNumberOfScalarVariables();

  if (numberOfScalarEquations < numberOfScalarVariables) {
    mlir::emitError(modelOp.getLoc())
        << "Underdetermined model. Found " << numberOfScalarEquations
        << " scalar equations and " << numberOfScalarVariables
        << " scalar variables.";

    return mlir::failure();
  }

  if (numberOfScalarEquations > numberOfScalarVariables) {
    mlir::emitError(modelOp.getLoc())
        << "Overdetermined model. Found " << numberOfScalarEquations
        << " scalar equations and " << numberOfScalarVariables
        << " scalar variables.";

    return mlir::failure();
  }

  // Apply the matching algorithm.
  MatchingGraph::MatchingOptions matchingOptions;
  matchingOptions.enableLeafNodesSimplification = enableSimplificationAlgorithm;
  matchingOptions.enableScalarization = enableScalarization;
  matchingOptions.scalarAccessThreshold = scalarAccessThreshold;

  using MatchingSolution = MatchingGraph::MatchingSolution;
  llvm::SmallVector<MatchingSolution> matchingSolutions;

  if (!matchingGraph->match(matchingSolutions, matchingOptions)) {
    mlir::emitError(modelOp.getLoc())
        << "Matching algorithm could not solve the matching problem";

    printMatchingGraph(*matchingGraph);
    return mlir::failure();
  }

  // Keep track of the old instances to be erased.
  llvm::DenseSet<EquationInstanceOp> toBeErased;

  for (const MatchingSolution &solution : matchingSolutions) {
    // Scalar equations and scalar variables are masked as array equations and
    // array variables, so there should always be some matched indices.
    assert(!solution.getEquationIndices().empty());
    assert(!solution.getVariableIndices().empty());

    EquationBridge &equationBridge =
        matchingGraph.getStorage().getEquation(solution.getEquation());

    VariableBridge &variableBridge =
        matchingGraph.getStorage().getVariable(solution.getVariable());

    size_t equationRank = equationBridge.getOp().getInductionVariables().size();

    size_t variableRank = variableBridge.getOriginalIndices().rank();

    mlir::OpBuilder::InsertionGuard guard(rewriter);
    rewriter.setInsertionPointAfter(equationBridge.getOp());

    auto matchedEquationOp = rewriter.create<EquationInstanceOp>(
        equationBridge.getOp().getLoc(), equationBridge.getOp().getTemplate());

    matchedEquationOp.getProperties() = equationBridge.getOp().getProperties();

    if (equationRank != 0) {
      if (mlir::failed(matchedEquationOp.setIndices(
              solution.getEquationIndices(), symbolTableCollection))) {
        return mlir::failure();
      }
    }

    IndexSet matchedVariableIndices = solution.getVariableIndices();

    if (variableRank == 0) {
      matchedEquationOp.getProperties().match =
          Variable(variableBridge.getName(), {});
    } else {
      matchedEquationOp.getProperties().match =
          Variable(variableBridge.getName(), solution.getVariableIndices());
    }

    // The equation must be solvable for the matched indices, which is not the
    // case if it accesses them only together with other ones, as in 'sum(x)'.
    llvm::SmallVector<VariableAccess> accesses;
    llvm::SmallVector<VariableAccess> writeAccesses;

    if (mlir::failed(
            matchedEquationOp.getAccesses(accesses, symbolTableCollection)) ||
        mlir::failed(matchedEquationOp.getWriteAccesses(
            writeAccesses, symbolTableCollection, accesses))) {
      return mlir::failure();
    }

    // An equation matched with an element within a reduction, as
    // 'sum(x) = 0', is
    // rewritten to access that element on its own.
    const IndexSet &equationIndices = matchedEquationOp.getProperties().indices;

    if (writeAccesses.empty() && matchedVariableIndices.size() == 1 &&
        (equationRank == 0 || equationIndices.size() == 1) &&
        mlir::succeeded(splitMatchedElementFromReduction(
            rewriter, matchedEquationOp, accesses, equationIndices,
            variableBridge.getName(), *matchedVariableIndices.begin()))) {
      accesses.clear();

      if (mlir::failed(
              matchedEquationOp.getAccesses(accesses, symbolTableCollection)) ||
          mlir::failed(matchedEquationOp.getWriteAccesses(
              writeAccesses, symbolTableCollection, accesses))) {
        return mlir::failure();
      }
    }

    if (writeAccesses.empty()) {
      llvm::StringRef name =
          variableBridge.getName().getLeafReference().getValue();

      return mlir::emitError(matchedEquationOp.getLoc())
             << "the equation is needed to compute an element of '" << name
             << "', but it uses '" << name << "' only as a whole";
    }

    // Mark the old instance as obsolete.
    toBeErased.insert(equationBridge.getOp());
  }

  // Erase the old equation instances.
  for (EquationInstanceOp equation : toBeErased) {
    rewriter.eraseOp(equation);
  }

  return mlir::success();
}

std::optional<MatchingGraphWrapper> MatchingPass::buildMatchingGraph(
    mlir::SymbolTableCollection &symbolTableCollection,
    llvm::ArrayRef<VariableOp> variableOps,
    llvm::ArrayRef<EquationInstanceOp> equationOps,
    llvm::function_ref<std::optional<IndexSet>(VariableOp)>
        matchableIndicesFn) {
  MatchingGraph graph(&getContext());
  auto storage = Storage::create();

  for (VariableOp variableOp : variableOps) {
    if (auto indices = matchableIndicesFn(variableOp)) {
      auto symbolRefAttr =
          mlir::SymbolRefAttr::get(variableOp.getSymNameAttr());

      auto &bridge = storage->addVariable(symbolRefAttr, std::move(*indices));
      graph.addVariable(&bridge);
    }
  }

  for (EquationInstanceOp equationOp : equationOps) {
    auto &bridge = storage->addEquation(
        static_cast<int64_t>(storage->getEquations().size()), equationOp,
        symbolTableCollection);

    if (auto accessAnalysis = getVariableAccessAnalysis(
            equationOp.getTemplate(), symbolTableCollection)) {
      bridge.setAccessAnalysis(*accessAnalysis);
    }

    graph.addEquation(&bridge);
  }

  return MatchingGraphWrapper(std::move(graph), std::move(storage));
}

namespace mlir::bmodelica {
std::unique_ptr<mlir::Pass> createMatchingPass() {
  return std::make_unique<MatchingPass>();
}

std::unique_ptr<mlir::Pass>
createMatchingPass(const MatchingPassOptions &options) {
  return std::make_unique<MatchingPass>(options);
}
} // namespace mlir::bmodelica
