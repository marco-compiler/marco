#define DEBUG_TYPE "runge-kutta"

#include "marco/Dialect/BaseModelica/Transforms/RungeKutta.h"
#include "marco/Dialect/BaseModelica/IR/Dialect.h"
#include "marco/Dialect/BaseModelica/Transforms/Modeling/Bridge.h"
#include "marco/Dialect/Runtime/IR/Dialect.h"
#include "marco/Modeling/DependencyGraph.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "llvm/ADT/ScopeExit.h"
#include "llvm/Support/Debug.h"

namespace mlir::bmodelica {
#define GEN_PASS_DEF_RUNGEKUTTAPASS
#include "marco/Dialect/BaseModelica/Transforms/Passes.h.inc"
} // namespace mlir::bmodelica

using namespace ::mlir::bmodelica;
using namespace ::mlir::bmodelica::bridge;

namespace {
/// The class represents the Butcher tableau used in the Runge-Kutta method.
/// A tableau of order N has the form
///   c | A
///     | b'
///     | b*'
/// in which:
///   - A ia matrix of NxN elements (named "coefficients")
///   - b is a vector of N elements (named "weights")
///   - b* is a vector of N elements (named "adaptive weights")
///   - c is a vector of N elements (named "nodes")
class ButcherTableau {
public:
  /// @name Explicit Runge-Kutta
  /// {

  static std::unique_ptr<ButcherTableau> eulerForward();
  static std::unique_ptr<ButcherTableau> rk4();

private:
  static std::unique_ptr<ButcherTableau> genericMidPoint(double alpha);

public:
  static std::unique_ptr<ButcherTableau> midpoint();
  static std::unique_ptr<ButcherTableau> heun();
  static std::unique_ptr<ButcherTableau> ralston();

  /// }
  /// @name Explicit & adaptive Runge-Kutta
  /// {

  static std::unique_ptr<ButcherTableau> heunEuler();
  static std::unique_ptr<ButcherTableau> bogackiShampine();
  static std::unique_ptr<ButcherTableau> fehlberg();
  static std::unique_ptr<ButcherTableau> cashKarp();
  static std::unique_ptr<ButcherTableau> dormandPrince();

  /// }
  /// @name Implicit Runge-Kutta
  /// {

  static std::unique_ptr<ButcherTableau> eulerBackward();

  /// }

  ButcherTableau(int rows, int columns);

  /// Get the number of rows of the coefficients matrix.
  int getRows() const;

  /// Get the number of columns of the coefficients matrix.
  int getColumns() const;

  double getCoefficient(int row, int column) const;

  bool hasNonZeroOrderCoefficients(int row) const;

  void setCoefficients(llvm::ArrayRef<double> coefficients);

  double getWeight(int column) const;

  void setWeights(llvm::ArrayRef<double> weights);

  bool isAdaptive() const;

  double getAdaptiveWeight(int column) const;

  /// Set the weights of the embedded method, together with the order of the
  /// error estimate (the lower order between the two methods).
  void setAdaptiveWeights(llvm::ArrayRef<double> adaptiveWeights,
                          int errorOrder);

  /// Get the order of the error estimate, or zero if the method is not
  /// adaptive. The local error is proportional to the time step raised to the
  /// order plus one.
  int getErrorOrder() const;

  double getNode(int row) const;

  void setNodes(llvm::ArrayRef<double> nodes);

private:
  int rows;
  int columns;
  llvm::SmallVector<double, 16> coefficients;
  llvm::SmallVector<double, 4> weights;
  llvm::SmallVector<double, 4> adaptiveWeights;
  int errorOrder = 0;
  llvm::SmallVector<double, 4> nodes;
};
} // namespace

std::unique_ptr<ButcherTableau> ButcherTableau::eulerForward() {
  // 0  |
  // ---|---
  //    | 1

  auto tableau = std::make_unique<ButcherTableau>(1, 1);

  tableau->setCoefficients(0);
  tableau->setNodes(0);
  tableau->setWeights(1);

  return tableau;
}

std::unique_ptr<ButcherTableau> ButcherTableau::rk4() {
  // clang-format off

  // 0    |
  // 1/2  | 1/2
  // 1/2  | 0    1/2
  // 1    | 0    0     1
  // -----|---------------------
  //      | 1/6  1/3   1/3   1/6

  auto tableau = std::make_unique<ButcherTableau>(4, 4);

  tableau->setCoefficients({
    0,   0,   0, 0,
    0.5, 0,   0, 0,
    0,   0.5, 0, 0,
    0,   0,   1, 0
  });

  tableau->setNodes({0, 0.5, 0.5, 1});
  tableau->setWeights({1.0 / 6, 1.0 / 3, 1.0 / 3, 1.0 / 6});

  return tableau;
  // clang-format on
}

std::unique_ptr<ButcherTableau> ButcherTableau::genericMidPoint(double alpha) {
  // clang-format off

  // 0      |
  // alpha  | alpha
  // -------|-----------------------------------------
  //        | 1 - 1 / (2 * alpha)     1 / (2 * alpha)

  auto tableau = std::make_unique<ButcherTableau>(2, 2);

  tableau->setCoefficients({
    0,     0,
    alpha, 0
  });

  tableau->setNodes({0, alpha});
  tableau->setWeights({1 - 1 / (2 * alpha), 1 / (2 * alpha)});

  return tableau;
  // clang-format on
}

std::unique_ptr<ButcherTableau> ButcherTableau::midpoint() {
  return genericMidPoint(0.5);
}

std::unique_ptr<ButcherTableau> ButcherTableau::heun() {
  return genericMidPoint(1);
}

std::unique_ptr<ButcherTableau> ButcherTableau::ralston() {
  return genericMidPoint(2.0 / 3);
}

std::unique_ptr<ButcherTableau> ButcherTableau::heunEuler() {
  // clang-format off

  // 0  | 0   0
  // 1  | 1   0
  // ---|-------
  //    | 1/2 1/2
  //    | 1   0

  auto tableau = std::make_unique<ButcherTableau>(2, 2);

  tableau->setCoefficients({
    0, 0,
    1, 0
  });

  tableau->setNodes({0, 1});
  tableau->setWeights({1.0 / 2, 1.0 / 2});
  tableau->setAdaptiveWeights({1, 0}, 1);

  return tableau;
  // clang-format on
}

std::unique_ptr<ButcherTableau> ButcherTableau::bogackiShampine() {
  // clang-format off

  // 0    |
  // 1/2  | 1/2
  // 3/4  | 0     3/4
  // 1    | 2/9   1/3   4/9
  // -----|-----------------------
  //      | 2/9   1/3   4/9   0
  //      | 7/24  1/4   1/3   1/8

  auto tableau = std::make_unique<ButcherTableau>(4, 4);

  tableau->setCoefficients({
    0,       0,       0,       0,
    1.0 / 2, 0,       0,       0,
    0,       3.0 / 4, 0,       0,
    2.0 / 9, 1.0 / 3, 4.0 / 9, 0
  });

  tableau->setNodes({0, 1.0 / 2, 3.0 / 4, 1});
  tableau->setWeights({2.0 / 9, 1.0 / 3, 4.0 / 9, 0});
  tableau->setAdaptiveWeights({7.0 / 24, 1.0 / 4, 1.0 / 3, 1.0 / 8}, 2);

  return tableau;
  // clang-format on
}

std::unique_ptr<ButcherTableau> ButcherTableau::fehlberg() {
  // clang-format off

  // 0      |
  // 1/4    | 1/4
  // 3/8    | 3/32        9/32
  // 12/13  | 1932/2197   -7200/2197    7296/2197
  // 1      | 439/216     -8            3680/513    -845/4104
  // 1/2    | -8/27       2             -3544/2565  1859/4104     -11/40
  // -------|------------------------------------------------------------------
  //        | 16/135      0             6656/12825  28561/56430   -9/50   2/55
  //        | 25/216      0             1408/2565   2197/4104     -1/5    0

  auto tableau = std::make_unique<ButcherTableau>(6, 6);

  tableau->setCoefficients({
    0,             0,              0,              0,             0,          0,
    1.0 / 4,       0,              0,              0,             0,          0,
    3.0 / 32,      9.0 / 32,       0,              0,             0,          0,
    1932.0 / 2197, -7200.0 / 2197, 7296.0 / 2197,  0,             0,          0,
    439.0 / 216,   -8,             3680.0 / 513,   -845.0 / 4104, 0,          0,
    -8.0 / 27,     2,              -3544.0 / 2565, 1859.0 / 4104, -11.0 / 40, 0
  });

  tableau->setNodes({0, 1.0 / 4, 3.0 / 8, 12.0 / 13, 1, 1.0 / 2});
  tableau->setWeights({16.0 / 135, 0, 6656.0 / 12825, 28561.0 / 56430, -9.0 / 50, 2.0 / 55});
  tableau->setAdaptiveWeights({25.0 / 216, 0, 1408.0 / 2565, 2197.0 / 4104, -1.0 / 5, 0}, 4);

  return tableau;
  // clang-format on
}

std::unique_ptr<ButcherTableau> ButcherTableau::cashKarp() {
  // clang-format off

  // 0    |
  // 1/5  | 1/5
  // 3/10 | 3/40        9/40
  // 3/5  | 3/10        -9/10    6/5
  // 1    | -11/54      5/2     -70/27      35/27
  // 7/8  | 1631/55296  175/512 575/13824   44275/110592  253/4096
  // -----|------------------------------------------------------------------
  //      | 37/378      0       250/621     125/594       0         512/1771
  //      | 2825/27648  0       18575/48384 13525/55296   277/14336 1/4

  auto tableau = std::make_unique<ButcherTableau>(6, 6);

  tableau->setCoefficients({
    0,              0,           0,             0,                0,            0,
    1.0 / 5,        0,           0,             0,                0,            0,
    3.0 / 40,       9.0 / 40,    0,             0,                0,            0,
    3.0 / 10,       -9.0 / 10,   6.0 / 5,       0,                0,            0,
    -11.0 / 54,     5.0 / 2,     -70.0 / 27,    35.0 / 27,        0,            0,
    1631.0 / 55296, 175.0 / 512, 575.0 / 13824, 44275.0 / 110592, 253.0 / 4096, 0
  });

  tableau->setNodes({0, 1.0 / 5, 3.0 / 10, 3.0 / 5, 1, 7.0 / 8});
  tableau->setWeights({37.0 / 378, 0, 250.0 / 621, 125.0 / 594, 0, 512.0 / 1771});
  tableau->setAdaptiveWeights({2825.0 / 27648, 0, 18575.0 / 48384, 13525.0 / 55296, 277.0 / 14336, 1.0 / 4}, 4);

  return tableau;
  // clang-format on
}

std::unique_ptr<ButcherTableau> ButcherTableau::dormandPrince() {
  // clang-format off

  // 0    |
  // 1/5  | 1/5
  // 3/10 | 3/40        9/40
  // 4/5  | 44/45       -56/15      32/9
  // 8/9  | 19372/6561  -25360/2187 64448/6561  -212/729
  // 1    | 9017/3168   -355/33     46732/5247  49/176    -5103/18656
  // 1    | 35/384      0           500/1113    125/192   -2187/6784    11/84
  // -----|--------------------------------------------------------------------
  //      | 35/384      0   500/1113    125/192   -2187/6784    11/84     0
  //      | 5179/57600  0   7571/16695  393/640   -92097/339200 187/2100  1/40

  auto tableau = std::make_unique<ButcherTableau>(7, 7);

  tableau->setCoefficients({
    0,              0,               0,              0,              0,               0,         0,
    1.0 / 5,        0,               0,              0,              0,               0,         0,
    3.0 / 40,       9.0 / 40,        0,              0,              0,               0,         0,
    44.0 / 45,      -56.0 / 15,      32.0 / 9,       0,              0,               0,         0,
    19372.0 / 6561, -25360.0 / 2187, 64448.0 / 6561, -212.0 / 729,   0,               0,         0,
    9017.0 / 3168,  -355.0 / 33,     46732.0 / 5247, 49.0 / 176,     -5103.0 / 18656, 0,         0,
    35.0 / 384,     0,               500.0 / 1113,   125.0 / 192,    -2187.0 / 6784,  11.0 / 84, 0
  });

  tableau->setNodes({0, 1.0 / 5, 3.0 / 10, 4.0 / 5, 8.0 / 9, 1, 1});
  tableau->setWeights({35.0 / 384, 0, 500.0 / 1113, 125.0 / 192, -2187.0 / 6784, 11.0 / 84, 0});
  tableau->setAdaptiveWeights({5179.0 / 57600, 0, 7571.0 / 16695, 393.0 / 640, -92097.0 / 339200, 187.0 / 2100, 1.0 / 40}, 4);

  return tableau;
  // clang-format on
}

std::unique_ptr<ButcherTableau> ButcherTableau::eulerBackward() {
  // clang-format off

  // 1  | 1
  // ---|---
  //    | 1

  auto tableau = std::make_unique<ButcherTableau>(1, 1);

  tableau->setCoefficients(1);
  tableau->setNodes(1);
  tableau->setWeights(1);

  return tableau;
  // clang-format on
}

ButcherTableau::ButcherTableau(int rows, int columns)
    : rows(rows), columns(columns) {
  assert(rows > 0);
  assert(columns > 0);
  coefficients.resize(rows * columns, 0);
  weights.resize(columns, 0);
  adaptiveWeights.resize(columns, 0);
  nodes.resize(rows, 0);
}

int ButcherTableau::getRows() const { return rows; }

int ButcherTableau::getColumns() const { return columns; }

double ButcherTableau::getCoefficient(int row, int column) const {
  assert(row >= 1 && row <= rows);
  assert(column >= 1 && column <= columns);
  return coefficients[(row - 1) * columns + (column - 1)];
}

bool ButcherTableau::hasNonZeroOrderCoefficients(int row) const {
  for (int i = 1; i <= columns; ++i) {
    if (getCoefficient(row, i) != 0) {
      return true;
    }
  }

  return false;
}

void ButcherTableau::setCoefficients(llvm::ArrayRef<double> newCoefficients) {
  assert(newCoefficients.size() == static_cast<size_t>(rows * columns));
  coefficients.clear();
  coefficients.append(newCoefficients.begin(), newCoefficients.end());
}

double ButcherTableau::getWeight(int column) const {
  assert(column >= 1 && column <= columns);
  return weights[column - 1];
}

void ButcherTableau::setWeights(llvm::ArrayRef<double> newWeights) {
  assert(newWeights.size() == static_cast<size_t>(columns));
  weights.clear();
  weights.append(newWeights.begin(), newWeights.end());
}

bool ButcherTableau::isAdaptive() const {
  return llvm::any_of(adaptiveWeights,
                      [](double weight) { return weight != 0; });
}

double ButcherTableau::getAdaptiveWeight(int column) const {
  assert(column >= 1 && column <= columns);
  return adaptiveWeights[column - 1];
}

void ButcherTableau::setAdaptiveWeights(
    llvm::ArrayRef<double> newAdaptiveWeights, int newErrorOrder) {
  assert(newAdaptiveWeights.size() == static_cast<size_t>(columns));
  adaptiveWeights.clear();
  adaptiveWeights.append(newAdaptiveWeights.begin(), newAdaptiveWeights.end());
  errorOrder = newErrorOrder;
}

int ButcherTableau::getErrorOrder() const {
  return isAdaptive() ? errorOrder : 0;
}

double ButcherTableau::getNode(int row) const {
  assert(row >= 1 && row <= rows);
  return nodes[row - 1];
}

void ButcherTableau::setNodes(llvm::ArrayRef<double> newNodes) {
  assert(newNodes.size() == static_cast<size_t>(rows));
  nodes.clear();
  nodes.append(newNodes.begin(), newNodes.end());
}

// Given a state variable of the model, returns the variable holding its next
// value.
using FutureVariablesMap = llvm::DenseMap<VariableOp, VariableOp>;

// Given a state variable of the model, returns the list of coefficients ('k')
// to be used for computing the next value.
using SlopeVariablesMap =
    llvm::DenseMap<VariableOp, llvm::SmallVector<VariableOp, 4>>;

// Given a state variable of the model, returns the variable holding the error
// for adaptive Runge-Kutta.
using ErrorVariablesMap = llvm::DenseMap<VariableOp, VariableOp>;

// For each stage, maps the variables of the model to the ones holding their
// values at that stage: the states to their stage values, the derivatives to
// the slopes, and the other variables the derivatives depend on to their
// values computed from the stage values of the states.
using StageVariablesMap =
    llvm::SmallVector<llvm::DenseMap<VariableOp, VariableOp>, 4>;

namespace {
class RungeKuttaPass
    : public mlir::bmodelica::impl::RungeKuttaPassBase<RungeKuttaPass> {
public:
  using RungeKuttaPassBase<RungeKuttaPass>::RungeKuttaPassBase;

  void runOnOperation() override;

private:
  std::optional<std::reference_wrapper<VariableAccessAnalysis>>
  getVariableAccessAnalysis(EquationTemplateOp equationTemplate,
                            mlir::SymbolTableCollection &symbolTableCollection);

  mlir::LogicalResult processModelOp(mlir::ModuleOp moduleOp, ModelOp modelOp);

  mlir::LogicalResult
  solveMainModel(mlir::IRRewriter &rewriter,
                 mlir::SymbolTableCollection &symbolTableCollection,
                 mlir::ModuleOp moduleOp, ModelOp modelOp,
                 llvm::ArrayRef<SCCOp> SCCs);

  /// Collect the SCCs computing the derivatives, together with the ones
  /// computing the variables the derivatives depend on.
  mlir::LogicalResult
  collectStageSCCs(mlir::SymbolTableCollection &symbolTableCollection,
                   ModelOp modelOp, llvm::ArrayRef<SCCOp> SCCs,
                   llvm::SmallVectorImpl<SCCOp> &stageSCCs);

  mlir::LogicalResult declareSupportVariables(
      mlir::IRRewriter &rewriter,
      mlir::SymbolTableCollection &symbolTableCollection, ModelOp modelOp,
      const ButcherTableau &tableau,
      llvm::ArrayRef<VariableOp> stateVariableOps,
      llvm::ArrayRef<SCCOp> stageSCCs, FutureVariablesMap &futureVars,
      SlopeVariablesMap &slopeVars, ErrorVariablesMap &errorVars,
      StageVariablesMap &stageVars);

  mlir::LogicalResult createTryStepFunction(
      mlir::IRRewriter &rewriter,
      mlir::SymbolTableCollection &symbolTableCollection,
      mlir::ModuleOp moduleOp, ModelOp modelOp,
      llvm::ArrayRef<VariableOp> stateVariableOps,
      llvm::ArrayRef<SCCOp> stageSCCs, GlobalVariableOp timeStepVariableOp,
      const FutureVariablesMap &futureVars, const SlopeVariablesMap &slopeVars,
      const StageVariablesMap &stageVars, const ButcherTableau &tableau);

  mlir::LogicalResult createEstimateErrorFunction(
      mlir::IRRewriter &rewriter,
      mlir::SymbolTableCollection &symbolTableCollection,
      mlir::ModuleOp moduleOp, ModelOp modelOp,
      llvm::ArrayRef<VariableOp> stateVariableOps,
      GlobalVariableOp timeStepVariableOp, const SlopeVariablesMap &slopeVars,
      const ErrorVariablesMap &errorVars, const ButcherTableau &tableau);

  mlir::LogicalResult
  createAcceptStepFunction(mlir::IRRewriter &rewriter,
                           mlir::SymbolTableCollection &symbolTableCollection,
                           mlir::ModuleOp moduleOp, ModelOp modelOp,
                           llvm::ArrayRef<VariableOp> stateVariableOps,
                           const FutureVariablesMap &futureVars);

  mlir::LogicalResult createUpdateNonStateVariablesFunction(
      mlir::RewriterBase &rewriter, mlir::ModuleOp moduleOp, ModelOp modelOp,
      llvm::ArrayRef<SCCOp> SCCs);

  mlir::LogicalResult
  computeSCCs(mlir::RewriterBase &rewriter,
              mlir::SymbolTableCollection &symbolTableCollection,
              ModelOp modelOp, DynamicOp dynamicOp,
              llvm::ArrayRef<EquationInstanceOp> equationOps);

  mlir::LogicalResult cleanModelOp(ModelOp modelOp);
};
} // namespace

void RungeKuttaPass::runOnOperation() {
  mlir::ModuleOp moduleOp = getOperation();
  llvm::SmallVector<ModelOp, 1> modelOps;

  walkClasses(moduleOp, [&](mlir::Operation *op) {
    if (auto modelOp = mlir::dyn_cast<ModelOp>(op)) {
      modelOps.push_back(modelOp);
    }
  });

  for (ModelOp modelOp : modelOps) {
    if (mlir::failed(processModelOp(moduleOp, modelOp))) {
      return signalPassFailure();
    }

    if (mlir::failed(cleanModelOp(modelOp))) {
      return signalPassFailure();
    }
  }
}

std::optional<std::reference_wrapper<VariableAccessAnalysis>>
RungeKuttaPass::getVariableAccessAnalysis(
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

mlir::LogicalResult RungeKuttaPass::processModelOp(mlir::ModuleOp moduleOp,
                                                   ModelOp modelOp) {
  mlir::IRRewriter rewriter(&getContext());
  mlir::SymbolTableCollection symbolTableCollection;

  llvm::SmallVector<SCCOp> mainSCCs;
  modelOp.collectDynamicSCCs(mainSCCs);

  llvm::SmallVector<VariableOp> variables;
  modelOp.collectVariables(variables);

  // Solve the 'main' model.
  if (mlir::failed(solveMainModel(rewriter, symbolTableCollection, moduleOp,
                                  modelOp, mainSCCs))) {
    return mlir::failure();
  }

  return mlir::success();
}

mlir::LogicalResult RungeKuttaPass::solveMainModel(
    mlir::IRRewriter &rewriter,
    mlir::SymbolTableCollection &symbolTableCollection, mlir::ModuleOp moduleOp,
    ModelOp modelOp, llvm::ArrayRef<SCCOp> SCCs) {
  std::unique_ptr<ButcherTableau> tableau;

  if (variant == "euler-forward") {
    tableau = ButcherTableau::eulerForward();
  } else if (variant == "rk4") {
    tableau = ButcherTableau::rk4();
  } else if (variant == "midpoint") {
    tableau = ButcherTableau::midpoint();
  } else if (variant == "heun") {
    tableau = ButcherTableau::heun();
  } else if (variant == "ralston") {
    tableau = ButcherTableau::ralston();
  } else if (variant == "heun-euler") {
    tableau = ButcherTableau::heunEuler();
  } else if (variant == "bogacki-shampine") {
    tableau = ButcherTableau::bogackiShampine();
  } else if (variant == "fehlberg") {
    tableau = ButcherTableau::fehlberg();
  } else if (variant == "cash-karp") {
    tableau = ButcherTableau::cashKarp();
  } else if (variant == "dormand-prince") {
    tableau = ButcherTableau::dormandPrince();
  } else if (variant == "euler-backward") {
    tableau = ButcherTableau::eulerBackward();
  } else {
    tableau = ButcherTableau::rk4();
  }

  FutureVariablesMap futureVars;
  SlopeVariablesMap slopeVars;
  ErrorVariablesMap errorVars;
  StageVariablesMap stageVars;

  auto cleanOnFailure = llvm::make_scope_exit([&]() {
    llvm::DenseSet<VariableOp> variableOps;

    for (const auto &entry : futureVars) {
      variableOps.insert(entry.getSecond());
    }

    for (const auto &entry : slopeVars) {
      variableOps.insert(entry.getSecond().begin(), entry.getSecond().end());
    }

    for (const auto &entry : errorVars) {
      variableOps.insert(entry.getSecond());
    }

    for (const auto &stage : stageVars) {
      for (const auto &entry : stage) {
        variableOps.insert(entry.getSecond());
      }
    }

    for (VariableOp variableOp : variableOps) {
      rewriter.eraseOp(variableOp);
    }
  });

  // Create a global variable storing the value of the requested time step.
  rewriter.setInsertionPointToEnd(moduleOp.getBody());

  auto timeStepVariableOp = rewriter.create<GlobalVariableOp>(
      modelOp.getLoc(), "timeStep", ArrayType::get({}, rewriter.getF64Type()));

  symbolTableCollection.getSymbolTable(moduleOp).insert(timeStepVariableOp);

  // Collect the state variables.
  llvm::SmallVector<VariableOp> allVariableOps;
  llvm::SmallVector<VariableOp> stateVariableOps;
  const DerivativesMap &derivativesMap = modelOp.getProperties().derivativesMap;
  modelOp.collectVariables(allVariableOps);

  for (VariableOp variableOp : allVariableOps) {
    if (derivativesMap.getDerivative(
            mlir::SymbolRefAttr::get(variableOp.getSymNameAttr()))) {
      stateVariableOps.push_back(variableOp);
    }
  }

  // Collect the SCCs to be computed at each stage.
  llvm::SmallVector<SCCOp> stageSCCs;

  if (mlir::failed(
          collectStageSCCs(symbolTableCollection, modelOp, SCCs, stageSCCs))) {
    return mlir::failure();
  }

  // Declare the additional variables needed for the Runge-Kutta method.
  if (mlir::failed(declareSupportVariables(
          rewriter, symbolTableCollection, modelOp, *tableau, stateVariableOps,
          stageSCCs, futureVars, slopeVars, errorVars, stageVars))) {
    return mlir::failure();
  }

  if (mlir::failed(createTryStepFunction(
          rewriter, symbolTableCollection, moduleOp, modelOp, stateVariableOps,
          stageSCCs, timeStepVariableOp, futureVars, slopeVars, stageVars,
          *tableau))) {
    return mlir::failure();
  }

  if (mlir::failed(createEstimateErrorFunction(
          rewriter, symbolTableCollection, moduleOp, modelOp, stateVariableOps,
          timeStepVariableOp, slopeVars, errorVars, *tableau))) {
    return mlir::failure();
  }

  if (mlir::failed(createAcceptStepFunction(rewriter, symbolTableCollection,
                                            moduleOp, modelOp, stateVariableOps,
                                            futureVars))) {
    return mlir::failure();
  }

  // The derivatives are computed again after each step, together with the
  // other variables, from the new values of the states.
  if (mlir::failed(createUpdateNonStateVariablesFunction(rewriter, moduleOp,
                                                         modelOp, SCCs))) {
    return mlir::failure();
  }

  cleanOnFailure.release();
  return mlir::success();
}

namespace {
VariableOp declareVariable(mlir::OpBuilder &builder, VariableOp variableOp,
                           llvm::StringRef prefix, mlir::Type elementType) {
  std::string name =
      getReservedVariableName(prefix.str() + variableOp.getSymName().str());

  auto variableType =
      VariableType::get(variableOp.getType().getShape(), elementType,
                        VariabilityProperty::none, IOProperty::none);

  return builder.create<VariableOp>(variableOp.getLoc(), name, variableType);
}

VariableOp declareRealVariable(mlir::OpBuilder &builder, VariableOp variableOp,
                               llvm::StringRef prefix) {
  return declareVariable(builder, variableOp, prefix,
                         RealType::get(builder.getContext()));
}

/// Get the indices of a state variable that are derived.
IndexSet getStateIndices(ModelOp modelOp, VariableOp stateVariableOp) {
  if (stateVariableOp.getType().getRank() == 0) {
    return {};
  }

  const DerivativesMap &derivativesMap = modelOp.getProperties().derivativesMap;

  if (auto indices = derivativesMap.getDerivedIndices(
          mlir::SymbolRefAttr::get(stateVariableOp.getSymNameAttr()))) {
    return indices->get();
  }

  return stateVariableOp.getIndices();
}
} // namespace

mlir::LogicalResult RungeKuttaPass::collectStageSCCs(
    mlir::SymbolTableCollection &symbolTableCollection, ModelOp modelOp,
    llvm::ArrayRef<SCCOp> SCCs, llvm::SmallVectorImpl<SCCOp> &stageSCCs) {
  const DerivativesMap &derivativesMap = modelOp.getProperties().derivativesMap;

  // The variables written and read by each SCC.
  llvm::DenseMap<SCCOp, llvm::SmallVector<mlir::SymbolRefAttr>> readVariables;
  llvm::DenseMap<mlir::SymbolRefAttr, llvm::SmallVector<SCCOp>> writingSCCs;
  llvm::SmallVector<SCCOp> worklist;

  for (SCCOp scc : SCCs) {
    llvm::SmallVector<EquationInstanceOp> equationOps;
    scc.collectEquations(equationOps);
    bool computesDerivative = false;

    for (EquationInstanceOp equationOp : equationOps) {
      mlir::SymbolRefAttr matchedVariable =
          equationOp.getProperties().match.name;

      writingSCCs[matchedVariable].push_back(scc);

      if (derivativesMap.getDerivedVariable(matchedVariable)) {
        computesDerivative = true;
      }

      llvm::SmallVector<VariableAccess> accesses;

      if (mlir::failed(
              equationOp.getAccesses(accesses, symbolTableCollection))) {
        return mlir::failure();
      }

      for (const VariableAccess &access : accesses) {
        readVariables[scc].push_back(access.getVariable());
      }
    }

    if (computesDerivative) {
      worklist.push_back(scc);
    }
  }

  llvm::DenseSet<SCCOp> collected;

  while (!worklist.empty()) {
    SCCOp scc = worklist.pop_back_val();

    if (!collected.insert(scc).second) {
      continue;
    }

    for (mlir::SymbolRefAttr variable : readVariables[scc]) {
      for (SCCOp writingSCC : writingSCCs[variable]) {
        if (!collected.contains(writingSCC)) {
          worklist.push_back(writingSCC);
        }
      }
    }
  }

  // Keep the original order.
  for (SCCOp scc : SCCs) {
    if (collected.contains(scc)) {
      stageSCCs.push_back(scc);
    }
  }

  return mlir::success();
}

mlir::LogicalResult RungeKuttaPass::declareSupportVariables(
    mlir::IRRewriter &rewriter,
    mlir::SymbolTableCollection &symbolTableCollection, ModelOp modelOp,
    const ButcherTableau &tableau, llvm::ArrayRef<VariableOp> stateVariableOps,
    llvm::ArrayRef<SCCOp> stageSCCs, FutureVariablesMap &futureVars,
    SlopeVariablesMap &slopeVars, ErrorVariablesMap &errorVars,
    StageVariablesMap &stageVars) {
  mlir::OpBuilder::InsertionGuard guard(rewriter);
  rewriter.setInsertionPointToEnd(modelOp.getBody());

  const DerivativesMap &derivativesMap = modelOp.getProperties().derivativesMap;
  int stages = tableau.getRows();
  stageVars.resize(stages);

  auto insert = [&](VariableOp variableOp) {
    symbolTableCollection.getSymbolTable(modelOp).insert(variableOp);
    return variableOp;
  };

  for (VariableOp variableOp : stateVariableOps) {
    // Declare the variable holding the next state value.
    futureVars[variableOp] =
        insert(declareRealVariable(rewriter, variableOp, "rk_"));

    // Declare the slope variables, which are the values of the derivative at
    // each stage.
    auto derivative = derivativesMap.getDerivative(
        mlir::SymbolRefAttr::get(variableOp.getSymNameAttr()));

    if (!derivative) {
      return mlir::failure();
    }

    auto derVariableOp =
        symbolTableCollection.lookupSymbolIn<VariableOp>(modelOp, *derivative);

    if (!derVariableOp) {
      return mlir::failure();
    }

    for (int i = 1; i <= stages; ++i) {
      VariableOp slopeVar = insert(declareRealVariable(
          rewriter, variableOp, "rk_k" + std::to_string(i) + "_"));

      slopeVars[variableOp].push_back(slopeVar);
      stageVars[i - 1][derVariableOp] = slopeVar;

      // Declare the variable holding the value of the state at the stage.
      stageVars[i - 1][variableOp] = insert(declareRealVariable(
          rewriter, variableOp, "rk_s" + std::to_string(i) + "_"));
    }

    // Declare the error variables.
    if (tableau.isAdaptive()) {
      errorVars[variableOp] =
          insert(declareRealVariable(rewriter, variableOp, "rk_e_"));
    }
  }

  // Declare the variables holding the values, at each stage, of the other
  // variables the derivatives depend on.
  for (SCCOp scc : stageSCCs) {
    llvm::SmallVector<EquationInstanceOp> equationOps;
    scc.collectEquations(equationOps);

    for (EquationInstanceOp equationOp : equationOps) {
      auto variableOp = symbolTableCollection.lookupSymbolIn<VariableOp>(
          modelOp, equationOp.getProperties().match.name);

      if (!variableOp) {
        return mlir::failure();
      }

      if (stageVars[0].contains(variableOp)) {
        continue;
      }

      for (int i = 1; i <= stages; ++i) {
        stageVars[i - 1][variableOp] = insert(declareVariable(
            rewriter, variableOp, "rk_a" + std::to_string(i) + "_",
            variableOp.getType().getElementType()));
      }
    }
  }

  return mlir::success();
}

namespace {
mlir::LogicalResult
createEquationInstances(llvm::SmallVectorImpl<EquationInstanceOp> &newEquations,
                        mlir::RewriterBase &rewriter, mlir::Location loc,
                        mlir::SymbolTableCollection &symbolTableCollection,
                        DynamicOp dynamicOp, EquationTemplateOp templateOp,
                        const IndexSet &indices, bool wrapWithSCC = false) {
  rewriter.setInsertionPointToEnd(dynamicOp.getBody());

  if (wrapWithSCC) {
    rewriter.setInsertionPointToEnd(dynamicOp.getBody());
    auto sccOp = rewriter.create<SCCOp>(loc);

    rewriter.setInsertionPointToStart(
        rewriter.createBlock(&sccOp.getBodyRegion()));
  }

  auto instanceOp = rewriter.create<EquationInstanceOp>(loc, templateOp);

  std::optional<VariableAccess> access = instanceOp.getAccessAtPath(
      symbolTableCollection, EquationPath(EquationPath::EquationSide::LEFT, 0));

  newEquations.push_back(instanceOp);

  if (!access) {
    return mlir::failure();
  }

  instanceOp.getProperties().match = Variable(indices, *access);
  instanceOp.getProperties().setIndices(indices);

  return mlir::success();
}

mlir::Value getTimeStep(mlir::OpBuilder &builder, mlir::Location loc,
                        GlobalVariableOp timeStepVariableOp) {
  mlir::Value timeStep =
      builder.create<GlobalVariableGetOp>(loc, timeStepVariableOp);

  return builder.create<LoadOp>(loc, timeStep);
}

mlir::Value getElement(mlir::OpBuilder &builder, mlir::Location loc,
                       VariableOp variableOp, mlir::ValueRange indices) {
  mlir::Value value = builder.create<VariableGetOp>(loc, variableOp);

  if (!indices.empty()) {
    value = builder.create<TensorExtractOp>(loc, value, indices);
  }

  return value;
}

/// Create the sum of the slopes multiplied by the given coefficients.
mlir::Value createWeightedSum(mlir::OpBuilder &builder, mlir::Location loc,
                              mlir::ValueRange indices,
                              llvm::ArrayRef<VariableOp> slopeVars,
                              llvm::ArrayRef<double> coefficients) {
  auto realType = RealType::get(builder.getContext());

  mlir::Value sum =
      builder.create<ConstantOp>(loc, RealAttr::get(builder.getContext(), 0));

  for (const auto &[slopeVar, coefficient] :
       llvm::zip(slopeVars, coefficients)) {
    if (coefficient == 0) {
      continue;
    }

    mlir::Value coefficientValue = builder.create<ConstantOp>(
        loc, RealAttr::get(builder.getContext(), coefficient));

    mlir::Value slope = getElement(builder, loc, slopeVar, indices);
    mlir::Value product =
        builder.create<MulOp>(loc, realType, coefficientValue, slope);

    sum = builder.create<AddOp>(loc, realType, sum, product);
  }

  return sum;
}

/// Create the equation 'lhs[i] = rhs(i)', with 'i' spanning the given indices
/// of the variable.
mlir::LogicalResult createVariableEquation(
    llvm::SmallVectorImpl<EquationInstanceOp> &newEquations,
    mlir::RewriterBase &rewriter, mlir::Location loc,
    mlir::SymbolTableCollection &symbolTableCollection, ModelOp modelOp,
    DynamicOp dynamicOp, VariableOp lhsVariableOp, const IndexSet &indices,
    llvm::function_ref<mlir::Value(mlir::OpBuilder &, mlir::ValueRange)>
        rhsBuilder,
    bool wrapWithSCC) {
  mlir::OpBuilder::InsertionGuard guard(rewriter);
  rewriter.setInsertionPointToEnd(modelOp.getBody());

  auto templateOp = rewriter.create<EquationTemplateOp>(loc);
  templateOp.createBody(lhsVariableOp.getType().getRank());
  rewriter.setInsertionPointToStart(templateOp.getBody());

  mlir::ValueRange inductions = templateOp.getInductionVariables();
  mlir::Value lhs = getElement(rewriter, loc, lhsVariableOp, inductions);
  mlir::Value rhs = rhsBuilder(rewriter, inductions);

  lhs = rewriter.create<EquationSideOp>(loc, lhs);
  rhs = rewriter.create<EquationSideOp>(loc, rhs);
  rewriter.create<EquationSidesOp>(loc, lhs, rhs);

  return createEquationInstances(newEquations, rewriter, loc,
                                 symbolTableCollection, dynamicOp, templateOp,
                                 indices, wrapWithSCC);
}

/// Clone an equation so that it computes the values at a stage. The time is
/// moved to the time of the stage, and the variables are replaced by their
/// values at the stage.
mlir::LogicalResult cloneEquationForStage(
    llvm::SmallVectorImpl<EquationInstanceOp> &newEquations,
    mlir::RewriterBase &rewriter, ModelOp modelOp, DynamicOp dynamicOp,
    EquationInstanceOp equationOp,
    const llvm::DenseMap<VariableOp, VariableOp> &stageVars,
    llvm::DenseMap<EquationTemplateOp, EquationTemplateOp> &clonedTemplates,
    mlir::SymbolTableCollection &symbolTableCollection,
    GlobalVariableOp timeStepVariableOp, double node) {
  mlir::OpBuilder::InsertionGuard guard(rewriter);
  EquationTemplateOp templateOp = equationOp.getTemplate();
  EquationTemplateOp &clonedTemplateOp = clonedTemplates[templateOp];

  auto getStageVariable = [&](mlir::SymbolRefAttr name) -> VariableOp {
    auto variableOp =
        symbolTableCollection.lookupSymbolIn<VariableOp>(modelOp, name);

    if (auto it = stageVars.find(variableOp); it != stageVars.end()) {
      return it->getSecond();
    }

    return nullptr;
  };

  if (!clonedTemplateOp) {
    rewriter.setInsertionPointToEnd(modelOp.getBody());

    clonedTemplateOp =
        mlir::cast<EquationTemplateOp>(rewriter.clone(*templateOp));

    llvm::SmallVector<TimeOp> timeOps;
    llvm::SmallVector<VariableGetOp> variableGetOps;

    clonedTemplateOp.walk([&](mlir::Operation *nestedOp) {
      if (auto timeOp = mlir::dyn_cast<TimeOp>(nestedOp)) {
        timeOps.push_back(timeOp);
      }

      if (auto variableGetOp = mlir::dyn_cast<VariableGetOp>(nestedOp)) {
        variableGetOps.push_back(variableGetOp);
      }
    });

    // t + c_i * h
    if (node != 0) {
      for (TimeOp timeOp : timeOps) {
        rewriter.setInsertionPointAfter(timeOp);
        mlir::Location loc = timeOp.getLoc();
        auto realType = RealType::get(rewriter.getContext());

        mlir::Value nodeValue = rewriter.create<ConstantOp>(
            loc, RealAttr::get(rewriter.getContext(), node));

        mlir::Value increment = rewriter.create<MulOp>(
            loc, realType, nodeValue,
            getTimeStep(rewriter, loc, timeStepVariableOp));

        auto stageTime =
            rewriter.create<AddOp>(loc, realType, timeOp, increment);

        rewriter.replaceAllUsesExcept(timeOp, stageTime, stageTime);
      }
    }

    for (VariableGetOp variableGetOp : variableGetOps) {
      if (VariableOp stageVariableOp = getStageVariable(
              mlir::FlatSymbolRefAttr::get(variableGetOp.getVariableAttr()))) {
        rewriter.setInsertionPoint(variableGetOp);

        rewriter.replaceOpWithNewOp<VariableGetOp>(variableGetOp,
                                                   stageVariableOp);
      }
    }
  }

  rewriter.setInsertionPointToEnd(dynamicOp.getBody());

  auto clonedEquationOp = rewriter.create<EquationInstanceOp>(
      equationOp.getLoc(), clonedTemplateOp);

  clonedEquationOp.getProperties() = equationOp.getProperties();
  newEquations.push_back(clonedEquationOp);

  VariableOp matchedVariableOp =
      getStageVariable(equationOp.getProperties().match.name);

  if (!matchedVariableOp) {
    return mlir::failure();
  }

  clonedEquationOp.getProperties().match.name =
      mlir::SymbolRefAttr::get(matchedVariableOp.getSymNameAttr());

  return mlir::success();
}
} // namespace

mlir::LogicalResult RungeKuttaPass::createTryStepFunction(
    mlir::IRRewriter &rewriter,
    mlir::SymbolTableCollection &symbolTableCollection, mlir::ModuleOp moduleOp,
    ModelOp modelOp, llvm::ArrayRef<VariableOp> stateVariableOps,
    llvm::ArrayRef<SCCOp> stageSCCs, GlobalVariableOp timeStepVariableOp,
    const FutureVariablesMap &futureVars, const SlopeVariablesMap &slopeVars,
    const StageVariablesMap &stageVars, const ButcherTableau &tableau) {
  mlir::OpBuilder::InsertionGuard guard(rewriter);

  // Create the function running the schedule.
  rewriter.setInsertionPointToEnd(moduleOp.getBody());

  auto functionOp = rewriter.create<mlir::runtime::FunctionOp>(
      modelOp.getLoc(), "tryStep",
      rewriter.getFunctionType(rewriter.getF64Type(), {}));

  mlir::Block *entryBlock = functionOp.addEntryBlock();
  rewriter.setInsertionPointToStart(entryBlock);

  // Set the time step in the global variable.
  mlir::Value timeStepArg = functionOp.getArgument(0);

  auto timeStepArray = rewriter.create<GlobalVariableGetOp>(
      timeStepArg.getLoc(), timeStepVariableOp);

  rewriter.create<StoreOp>(timeStepArg.getLoc(), timeStepArg, timeStepArray);

  // Create the schedule operation.
  rewriter.setInsertionPointToEnd(modelOp.getBody());

  auto scheduleOp = rewriter.create<ScheduleOp>(modelOp.getLoc(), "rk_step");
  rewriter.createBlock(&scheduleOp.getBodyRegion());
  rewriter.setInsertionPointToStart(scheduleOp.getBody());

  auto dynamicOp = rewriter.create<DynamicOp>(modelOp.getLoc());
  rewriter.createBlock(&dynamicOp.getBodyRegion());
  rewriter.setInsertionPointToStart(dynamicOp.getBody());

  // Create the equations.
  llvm::SmallVector<EquationInstanceOp> newEquations;

  auto eraseNewEquationsOnFailure = llvm::make_scope_exit([&]() {
    llvm::DenseSet<EquationTemplateOp> templateOps;

    for (EquationInstanceOp equationOp : newEquations) {
      templateOps.insert(equationOp.getTemplate());
      rewriter.eraseOp(equationOp);
    }

    for (EquationTemplateOp templateOp : templateOps) {
      rewriter.eraseOp(templateOp);
    }
  });

  mlir::Location loc = functionOp.getLoc();
  auto realType = RealType::get(rewriter.getContext());
  int stages = tableau.getRows();

  for (int i = 1; i <= stages; ++i) {
    const auto &currentStageVars = stageVars[i - 1];

    // The values of the states at the stage:
    // x + h * sum_(j = 1 to stages)(a_ij * k_j)
    llvm::SmallVector<double, 4> coefficients;

    for (int j = 1, columns = tableau.getColumns(); j <= columns; ++j) {
      coefficients.push_back(tableau.getCoefficient(i, j));
    }

    for (VariableOp stateVariableOp : stateVariableOps) {
      auto stageVarIt = currentStageVars.find(stateVariableOp);
      auto slopeVarsIt = slopeVars.find(stateVariableOp);

      if (stageVarIt == currentStageVars.end() ||
          slopeVarsIt == slopeVars.end()) {
        return mlir::failure();
      }

      auto rhsBuilder = [&](mlir::OpBuilder &builder,
                            mlir::ValueRange indices) -> mlir::Value {
        mlir::Value state = getElement(builder, loc, stateVariableOp, indices);

        if (!tableau.hasNonZeroOrderCoefficients(i)) {
          return state;
        }

        mlir::Value sum = createWeightedSum(
            builder, loc, indices, slopeVarsIt->getSecond(), coefficients);

        mlir::Value increment = builder.create<MulOp>(
            loc, realType, getTimeStep(builder, loc, timeStepVariableOp), sum);

        return builder.create<AddOp>(loc, realType, state, increment);
      };

      if (mlir::failed(createVariableEquation(
              newEquations, rewriter, loc, symbolTableCollection, modelOp,
              dynamicOp, stageVarIt->getSecond(),
              getStateIndices(modelOp, stateVariableOp), rhsBuilder, false))) {
        return mlir::failure();
      }
    }

    // The derivatives at the stage, together with the variables they depend
    // on.
    llvm::DenseMap<EquationTemplateOp, EquationTemplateOp> clonedTemplates;

    for (SCCOp scc : stageSCCs) {
      llvm::SmallVector<EquationInstanceOp> equationOps;
      scc.collectEquations(equationOps);

      for (EquationInstanceOp equationOp : equationOps) {
        if (mlir::failed(cloneEquationForStage(
                newEquations, rewriter, modelOp, dynamicOp, equationOp,
                currentStageVars, clonedTemplates, symbolTableCollection,
                timeStepVariableOp, tableau.getNode(i)))) {
          return mlir::failure();
        }
      }
    }
  }

  // The next values of the states:
  // x + h * sum_(i = 1 to stages)(b_i * k_i)
  llvm::SmallVector<double, 4> weights;

  for (int i = 1, columns = tableau.getColumns(); i <= columns; ++i) {
    weights.push_back(tableau.getWeight(i));
  }

  for (VariableOp stateVariableOp : stateVariableOps) {
    auto futureVarIt = futureVars.find(stateVariableOp);
    auto slopeVarsIt = slopeVars.find(stateVariableOp);

    if (futureVarIt == futureVars.end() || slopeVarsIt == slopeVars.end()) {
      return mlir::failure();
    }

    auto rhsBuilder = [&](mlir::OpBuilder &builder,
                          mlir::ValueRange indices) -> mlir::Value {
      mlir::Value state = getElement(builder, loc, stateVariableOp, indices);

      mlir::Value sum = createWeightedSum(builder, loc, indices,
                                          slopeVarsIt->getSecond(), weights);

      mlir::Value increment = builder.create<MulOp>(
          loc, realType, getTimeStep(builder, loc, timeStepVariableOp), sum);

      return builder.create<AddOp>(loc, realType, state, increment);
    };

    if (mlir::failed(createVariableEquation(
            newEquations, rewriter, loc, symbolTableCollection, modelOp,
            dynamicOp, futureVarIt->getSecond(),
            getStateIndices(modelOp, stateVariableOp), rhsBuilder, false))) {
      return mlir::failure();
    }
  }

  if (mlir::failed(computeSCCs(rewriter, symbolTableCollection, modelOp,
                               dynamicOp, newEquations))) {
    return mlir::failure();
  }

  // Call the schedule.
  rewriter.setInsertionPointToEnd(entryBlock);
  rewriter.create<RunScheduleOp>(modelOp.getLoc(), scheduleOp);
  rewriter.create<mlir::runtime::ReturnOp>(modelOp.getLoc());

  eraseNewEquationsOnFailure.release();
  return mlir::success();
}

mlir::LogicalResult RungeKuttaPass::createEstimateErrorFunction(
    mlir::IRRewriter &rewriter,
    mlir::SymbolTableCollection &symbolTableCollection, mlir::ModuleOp moduleOp,
    ModelOp modelOp, llvm::ArrayRef<VariableOp> stateVariableOps,
    GlobalVariableOp timeStepVariableOp, const SlopeVariablesMap &slopeVars,
    const ErrorVariablesMap &errorVars, const ButcherTableau &tableau) {
  mlir::OpBuilder::InsertionGuard guard(rewriter);

  // Create the function running the schedule.
  rewriter.setInsertionPointToEnd(moduleOp.getBody());

  auto functionOp = rewriter.create<mlir::runtime::FunctionOp>(
      modelOp.getLoc(), "estimateError",
      rewriter.getFunctionType({}, rewriter.getF64Type()));

  mlir::Block *entryBlock = functionOp.addEntryBlock();
  rewriter.setInsertionPointToStart(entryBlock);

  llvm::SmallVector<mlir::Value, 1> functionResults;

  if (!tableau.isAdaptive()) {
    // The error estimate can be computed only in case of adaptive Runge-Kutta
    // methods.
    functionResults.push_back(rewriter.create<ConstantOp>(
        functionOp.getLoc(), rewriter.getF64FloatAttr(0)));
  } else {
    // Create the schedule operation.
    rewriter.setInsertionPointToEnd(modelOp.getBody());

    auto scheduleOp = rewriter.create<ScheduleOp>(modelOp.getLoc(), "rk_error");
    rewriter.createBlock(&scheduleOp.getBodyRegion());
    rewriter.setInsertionPointToStart(scheduleOp.getBody());

    auto dynamicOp = rewriter.create<DynamicOp>(modelOp.getLoc());
    rewriter.createBlock(&dynamicOp.getBodyRegion());
    rewriter.setInsertionPointToStart(dynamicOp.getBody());

    // Create the equations.
    llvm::SmallVector<EquationInstanceOp> newEquations;

    auto eraseNewEquationsOnFailure = llvm::make_scope_exit([&]() {
      llvm::DenseSet<EquationTemplateOp> templateOps;

      for (EquationInstanceOp equationOp : newEquations) {
        templateOps.insert(equationOp.getTemplate());
        rewriter.eraseOp(equationOp);
      }

      for (EquationTemplateOp templateOp : templateOps) {
        rewriter.eraseOp(templateOp);
      }
    });

    mlir::Location loc = functionOp.getLoc();
    auto realType = RealType::get(rewriter.getContext());

    // |h * sum_(i = 1 to stages)((b_i - (b*)_i) * k_i)|
    llvm::SmallVector<double, 4> weights;

    for (int i = 1, columns = tableau.getColumns(); i <= columns; ++i) {
      weights.push_back(tableau.getWeight(i) - tableau.getAdaptiveWeight(i));
    }

    for (VariableOp variableOp : stateVariableOps) {
      auto errorVarsIt = errorVars.find(variableOp);
      auto slopeVarsIt = slopeVars.find(variableOp);

      if (errorVarsIt == errorVars.end() || slopeVarsIt == slopeVars.end()) {
        return mlir::failure();
      }

      auto rhsBuilder = [&](mlir::OpBuilder &builder,
                            mlir::ValueRange indices) -> mlir::Value {
        mlir::Value sum = createWeightedSum(builder, loc, indices,
                                            slopeVarsIt->getSecond(), weights);

        mlir::Value error = builder.create<MulOp>(
            loc, realType, getTimeStep(builder, loc, timeStepVariableOp), sum);

        return builder.create<AbsOp>(loc, realType, error);
      };

      if (mlir::failed(createVariableEquation(
              newEquations, rewriter, loc, symbolTableCollection, modelOp,
              dynamicOp, errorVarsIt->getSecond(),
              getStateIndices(modelOp, variableOp), rhsBuilder, true))) {
        return mlir::failure();
      }
    }

    // Call the schedule.
    rewriter.setInsertionPointToEnd(entryBlock);
    rewriter.create<RunScheduleOp>(modelOp.getLoc(), scheduleOp);

    // Compute the maximum error.
    mlir::Value error = rewriter.create<ConstantOp>(
        functionOp.getLoc(), RealAttr::get(rewriter.getContext(), 0));

    for (VariableOp variableOp : stateVariableOps) {
      auto errorVarsIt = errorVars.find(variableOp);

      if (errorVarsIt == errorVars.end()) {
        return mlir::failure();
      }

      mlir::Value variableError = rewriter.create<QualifiedVariableGetOp>(
          functionOp.getLoc(), errorVarsIt->getSecond());

      if (mlir::isa<mlir::TensorType>(variableError.getType())) {
        variableError =
            rewriter.create<MaxOp>(functionOp.getLoc(), variableError);
      }

      error = rewriter.create<MaxOp>(functionOp.getLoc(), error, variableError);
    }

    error = rewriter.create<CastOp>(functionOp.getLoc(), rewriter.getF64Type(),
                                    error);

    functionResults.push_back(error);
    eraseNewEquationsOnFailure.release();
  }

  rewriter.create<mlir::runtime::ReturnOp>(modelOp.getLoc(), functionResults);

  // Create the function returning the order of the error estimate, used by the
  // runtime library to choose the time step.
  rewriter.setInsertionPointToEnd(moduleOp.getBody());

  auto errorOrderFunctionOp = rewriter.create<mlir::runtime::FunctionOp>(
      modelOp.getLoc(), "getErrorEstimateOrder",
      rewriter.getFunctionType({}, rewriter.getI64Type()));

  rewriter.setInsertionPointToStart(errorOrderFunctionOp.addEntryBlock());

  mlir::Value errorOrder = rewriter.create<ConstantOp>(
      errorOrderFunctionOp.getLoc(),
      rewriter.getI64IntegerAttr(tableau.getErrorOrder()));

  rewriter.create<mlir::runtime::ReturnOp>(errorOrderFunctionOp.getLoc(),
                                           errorOrder);

  return mlir::success();
}

mlir::LogicalResult RungeKuttaPass::createAcceptStepFunction(
    mlir::IRRewriter &rewriter,
    mlir::SymbolTableCollection &symbolTableCollection, mlir::ModuleOp moduleOp,
    ModelOp modelOp, llvm::ArrayRef<VariableOp> stateVariableOps,
    const FutureVariablesMap &futureVars) {
  mlir::OpBuilder::InsertionGuard guard(rewriter);

  // Create the function running the schedule.
  rewriter.setInsertionPointToEnd(moduleOp.getBody());

  auto functionOp = rewriter.create<mlir::runtime::FunctionOp>(
      modelOp.getLoc(), "acceptStep", rewriter.getFunctionType({}, {}));

  mlir::Block *entryBlock = functionOp.addEntryBlock();
  rewriter.setInsertionPointToStart(entryBlock);

  // Create the schedule operation.
  rewriter.setInsertionPointToEnd(modelOp.getBody());

  auto scheduleOp = rewriter.create<ScheduleOp>(modelOp.getLoc(), "rk_accept");
  rewriter.createBlock(&scheduleOp.getBodyRegion());
  rewriter.setInsertionPointToStart(scheduleOp.getBody());

  auto dynamicOp = rewriter.create<DynamicOp>(modelOp.getLoc());
  rewriter.createBlock(&dynamicOp.getBodyRegion());
  rewriter.setInsertionPointToStart(dynamicOp.getBody());

  // Create the equations.
  llvm::SmallVector<EquationInstanceOp> newEquations;

  auto eraseNewEquationsOnFailure = llvm::make_scope_exit([&]() {
    llvm::DenseSet<EquationTemplateOp> templateOps;

    for (EquationInstanceOp equationOp : newEquations) {
      templateOps.insert(equationOp.getTemplate());
      rewriter.eraseOp(equationOp);
    }

    for (EquationTemplateOp templateOp : templateOps) {
      rewriter.eraseOp(templateOp);
    }
  });

  mlir::Location loc = functionOp.getLoc();

  for (VariableOp variableOp : stateVariableOps) {
    auto futureVarsIt = futureVars.find(variableOp);

    if (futureVarsIt == futureVars.end()) {
      return mlir::failure();
    }

    auto rhsBuilder = [&](mlir::OpBuilder &builder,
                          mlir::ValueRange indices) -> mlir::Value {
      return getElement(builder, loc, futureVarsIt->getSecond(), indices);
    };

    if (mlir::failed(createVariableEquation(
            newEquations, rewriter, loc, symbolTableCollection, modelOp,
            dynamicOp, variableOp, getStateIndices(modelOp, variableOp),
            rhsBuilder, true))) {
      return mlir::failure();
    }
  }

  // Call the schedule.
  rewriter.setInsertionPointToEnd(entryBlock);
  rewriter.create<RunScheduleOp>(modelOp.getLoc(), scheduleOp);
  rewriter.create<mlir::runtime::ReturnOp>(modelOp.getLoc());

  eraseNewEquationsOnFailure.release();
  return mlir::success();
}

mlir::LogicalResult RungeKuttaPass::createUpdateNonStateVariablesFunction(
    mlir::RewriterBase &rewriter, mlir::ModuleOp moduleOp, ModelOp modelOp,
    llvm::ArrayRef<SCCOp> SCCs) {
  mlir::OpBuilder::InsertionGuard guard(rewriter);

  // Create the function running the schedule.
  rewriter.setInsertionPointToEnd(moduleOp.getBody());

  auto functionOp = rewriter.create<mlir::runtime::FunctionOp>(
      modelOp.getLoc(), "updateNonStateVariables",
      rewriter.getFunctionType({}, {}));

  mlir::Block *entryBlock = functionOp.addEntryBlock();
  rewriter.setInsertionPointToStart(entryBlock);

  if (!SCCs.empty()) {
    rewriter.setInsertionPointToEnd(modelOp.getBody());

    // Create the schedule operation.
    auto scheduleOp = rewriter.create<ScheduleOp>(modelOp.getLoc(), "dynamic");
    rewriter.createBlock(&scheduleOp.getBodyRegion());
    rewriter.setInsertionPointToStart(scheduleOp.getBody());

    auto dynamicOp = rewriter.create<DynamicOp>(modelOp.getLoc());
    rewriter.createBlock(&dynamicOp.getBodyRegion());
    rewriter.setInsertionPointToStart(dynamicOp.getBody());

    for (SCCOp scc : SCCs) {
      scc->moveBefore(dynamicOp.getBody(), dynamicOp.getBody()->end());
    }

    // Call the schedule.
    rewriter.setInsertionPointToEnd(entryBlock);
    rewriter.create<RunScheduleOp>(modelOp.getLoc(), scheduleOp);
  }

  rewriter.setInsertionPointToEnd(entryBlock);
  rewriter.create<mlir::runtime::ReturnOp>(modelOp.getLoc());
  return mlir::success();
}

mlir::LogicalResult
RungeKuttaPass::computeSCCs(mlir::RewriterBase &rewriter,
                            mlir::SymbolTableCollection &symbolTableCollection,
                            ModelOp modelOp, DynamicOp dynamicOp,
                            llvm::ArrayRef<EquationInstanceOp> equationOps) {
  auto storage = bridge::Storage::create();
  llvm::SmallVector<EquationBridge *> equationPtrs;

  for (VariableOp variableOp : modelOp.getVariables()) {
    storage->addVariable(variableOp);
  }

  for (EquationInstanceOp equation : equationOps) {
    auto &bridge = storage->addEquation(
        static_cast<int64_t>(storage->getEquations().size()), equation,
        symbolTableCollection);

    if (auto accessAnalysis = getVariableAccessAnalysis(
            equation.getTemplate(), symbolTableCollection)) {
      bridge.setAccessAnalysis(*accessAnalysis);
    }

    equationPtrs.push_back(&bridge);
  }

  using DependencyGraph =
      marco::modeling::DependencyGraph<VariableBridge *, EquationBridge *>;

  DependencyGraph dependencyGraph(rewriter.getContext());
  dependencyGraph.addEquations(equationPtrs);

  llvm::SmallVector<DependencyGraph::SCC> SCCs = dependencyGraph.getSCCs();
  rewriter.setInsertionPointToEnd(dynamicOp.getBody());

  for (const DependencyGraph::SCC &scc : SCCs) {
    auto sccOp = rewriter.create<SCCOp>(modelOp.getLoc());
    mlir::OpBuilder::InsertionGuard sccGuard(rewriter);

    rewriter.setInsertionPointToStart(
        rewriter.createBlock(&sccOp.getBodyRegion()));

    for (const auto &sccElement : scc) {
      const auto &equation = dependencyGraph[*sccElement];
      const IndexSet &indices = sccElement.getIndices();

      size_t numOfInductions = equation->getOp().getInductionVariables().size();
      bool isScalarEquation = numOfInductions == 0;

      llvm::SmallVector<VariableAccess> accesses;
      llvm::SmallVector<VariableAccess> writeAccesses;

      if (mlir::failed(
              equation->getOp().getAccesses(accesses, symbolTableCollection))) {
        return mlir::failure();
      }

      if (mlir::failed(equation->getOp().getWriteAccesses(
              writeAccesses, symbolTableCollection, accesses))) {
        return mlir::failure();
      }

      llvm::sort(writeAccesses,
                 [](const VariableAccess &first, const VariableAccess &second) {
                   if (first.getAccessFunction().isAffine() &&
                       !second.getAccessFunction().isAffine()) {
                     return true;
                   }

                   if (!first.getAccessFunction().isAffine() &&
                       second.getAccessFunction().isAffine()) {
                     return false;
                   }

                   return first < second;
                 });

      auto clonedOp = mlir::cast<EquationInstanceOp>(
          rewriter.clone(*equation->getOp().getOperation()));

      IndexSet slicedIndices;

      if (!isScalarEquation) {
        slicedIndices = indices.takeFirstDimensions(numOfInductions);
      }

      if (mlir::failed(
              clonedOp.setIndices(slicedIndices, symbolTableCollection))) {
        return mlir::failure();
      }
    }
  }

  for (EquationInstanceOp equationOp : equationOps) {
    rewriter.eraseOp(equationOp);
  }

  return mlir::success();
}

mlir::LogicalResult RungeKuttaPass::cleanModelOp(ModelOp modelOp) {
  mlir::RewritePatternSet patterns(&getContext());
  ModelOp::getCleaningPatterns(patterns, &getContext());
  mlir::GreedyRewriteConfig config;
  config.enableFolding();
  return mlir::applyPatternsGreedily(modelOp, std::move(patterns), config);
}

namespace mlir::bmodelica {
std::unique_ptr<mlir::Pass> createRungeKuttaPass() {
  return std::make_unique<RungeKuttaPass>();
}

std::unique_ptr<mlir::Pass>
createRungeKuttaPass(const RungeKuttaPassOptions &options) {
  return std::make_unique<RungeKuttaPass>(options);
}
} // namespace mlir::bmodelica
