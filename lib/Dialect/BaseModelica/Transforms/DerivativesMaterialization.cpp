#include "marco/Dialect/BaseModelica/Transforms/DerivativesMaterialization.h"
#include "marco/Dialect/BaseModelica/IR/Dialect.h"
#include "mlir/IR/Threading.h"
#include "llvm/ADT/SetVector.h"

namespace mlir::bmodelica {
#define GEN_PASS_DEF_DERIVATIVESMATERIALIZATIONPASS
#include "marco/Dialect/BaseModelica/Transforms/Passes.h.inc"
} // namespace mlir::bmodelica

using namespace ::mlir::bmodelica;

namespace {
/// The derived indices found while analyzing a single equation or algorithm,
/// in the order in which they have been encountered.
using DerivedIndicesList =
    llvm::SmallVector<std::pair<mlir::SymbolRefAttr, IndexSet>, 1>;

class DerivativesMaterializationPass
    : public impl::DerivativesMaterializationPassBase<
          DerivativesMaterializationPass> {
public:
  using DerivativesMaterializationPassBase<
      DerivativesMaterializationPass>::DerivativesMaterializationPassBase;

  void runOnOperation() override;

private:
  mlir::LogicalResult processModelOp(ModelOp modelOp);

  mlir::LogicalResult collectDerivedIndices(
      ModelOp modelOp, mlir::SymbolTableCollection &symbolTables,
      DerivedIndicesList &result, EquationInstanceOp equationInstanceOp) const;

  mlir::LogicalResult collectDerivedIndices(
      ModelOp modelOp, mlir::SymbolTableCollection &symbolTables,
      DerivedIndicesList &result, AlgorithmOp algorithmOp) const;

  mlir::LogicalResult collectDerivedIndicesInAlgorithmRegion(
      ModelOp modelOp, mlir::SymbolTableCollection &symbolTables,
      DerivedIndicesList &result, mlir::Region &region) const;

  mlir::LogicalResult createDerivativeVariables(
      ModelOp modelOp, mlir::SymbolTableCollection &symbolTables,
      DerivativesMap &derivativesMap,
      const llvm::SetVector<mlir::SymbolRefAttr> &newDifferentialVariables);
};
} // namespace

void DerivativesMaterializationPass::runOnOperation() {
  llvm::SmallVector<ModelOp, 1> modelOps;

  walkClasses(getOperation(), [&](mlir::Operation *op) {
    if (auto modelOp = mlir::dyn_cast<ModelOp>(op)) {
      modelOps.push_back(modelOp);
    }
  });

  if (mlir::failed(mlir::failableParallelForEach(
          &getContext(), modelOps, [&](mlir::Operation *op) {
            return processModelOp(mlir::cast<ModelOp>(op));
          }))) {
    return signalPassFailure();
  }

  markAnalysesPreserved<DerivativesMap>();
}

namespace {
mlir::LogicalResult
getAccess(mlir::Value value,
          llvm::SmallVectorImpl<mlir::FlatSymbolRefAttr> &symbols,
          llvm::SmallVectorImpl<mlir::Value> &indices) {
  mlir::Operation *definingOp = value.getDefiningOp();

  if (auto variableGetOp = mlir::dyn_cast<VariableGetOp>(definingOp)) {
    symbols.push_back(
        mlir::FlatSymbolRefAttr::get(variableGetOp.getVariableAttr()));

    std::reverse(symbols.begin(), symbols.end());
    std::reverse(indices.begin(), indices.end());

    return mlir::success();
  }

  if (auto componentGetOp = mlir::dyn_cast<ComponentGetOp>(definingOp)) {
    symbols.push_back(
        mlir::FlatSymbolRefAttr::get(componentGetOp.getComponentNameAttr()));

    return getAccess(componentGetOp.getVariable(), symbols, indices);
  }

  if (auto extractOp = mlir::dyn_cast<TensorExtractOp>(definingOp)) {
    for (size_t i = 0, e = extractOp.getIndices().size(); i < e; ++i) {
      indices.push_back(extractOp.getIndices()[e - i - 1]);
    }

    return getAccess(extractOp.getTensor(), symbols, indices);
  }

  if (auto viewOp = mlir::dyn_cast<TensorViewOp>(definingOp)) {
    for (size_t i = 0, e = viewOp.getSubscriptions().size(); i < e; ++i) {
      indices.push_back(viewOp.getSubscriptions()[e - i - 1]);
    }

    return getAccess(viewOp.getSource(), symbols, indices);
  }

  return mlir::failure();
}

mlir::SymbolRefAttr
getSymbolRefFromPath(llvm::ArrayRef<mlir::FlatSymbolRefAttr> symbols) {
  assert(!symbols.empty());
  return mlir::SymbolRefAttr::get(symbols[0].getAttr(), symbols.drop_front());
}

VariableOp resolveVariable(ModelOp modelOp,
                           mlir::SymbolTableCollection &symbolTableCollection,
                           mlir::SymbolRefAttr variable) {
  auto moduleOp = modelOp->getParentOfType<mlir::ModuleOp>();

  auto variableOp = symbolTableCollection.lookupSymbolIn<VariableOp>(
      modelOp, variable.getRootReference());

  for (mlir::FlatSymbolRefAttr component : variable.getNestedReferences()) {
    auto recordOp = mlir::cast<RecordOp>(
        mlir::cast<RecordType>(variableOp.getType().unwrap())
            .getRecordOp(symbolTableCollection, moduleOp));

    variableOp = symbolTableCollection.lookupSymbolIn<VariableOp>(
        recordOp, component.getAttr());
  }

  return variableOp;
}

mlir::LogicalResult removeDerOps(mlir::Region &region, ModelOp modelOp,
                                 mlir::SymbolTableCollection &symbolTables,
                                 const DerivativesMap &derivativesMap) {
  mlir::IRRewriter rewriter(region.getContext());
  llvm::SmallVector<DerOp> derOps;
  region.walk([&](DerOp derOp) { derOps.push_back(derOp); });

  for (DerOp derOp : derOps) {
    rewriter.setInsertionPoint(derOp);

    llvm::SmallVector<mlir::FlatSymbolRefAttr, 3> symbols;
    llvm::SmallVector<mlir::Value, 3> indices;

    if (mlir::failed(getAccess(derOp.getOperand(), symbols, indices))) {
      return mlir::failure();
    }

    mlir::SymbolRefAttr variableName = getSymbolRefFromPath(symbols);
    auto derivativeName = derivativesMap.getDerivative(variableName);

    if (!derivativeName) {
      return mlir::failure();
    }

    VariableOp variableOp =
        ::resolveVariable(modelOp, symbolTables, *derivativeName);
    mlir::Value replacement =
        rewriter.create<VariableGetOp>(derOp.getLoc(), variableOp);

    if (!indices.empty()) {
      replacement =
          rewriter.create<TensorViewOp>(derOp.getLoc(), replacement, indices);
    }

    if (auto tensorType =
            mlir::dyn_cast<mlir::TensorType>(replacement.getType());
        tensorType && tensorType.getRank() == 0) {
      replacement = rewriter.create<TensorExtractOp>(
          derOp.getLoc(), replacement, mlir::ValueRange());
    }

    rewriter.replaceOp(derOp, replacement);
  }

  return mlir::success();
}
} // namespace

namespace {
/// Whether the derivative of a variable is zero. This is the case for the
/// read-only variables, which don't change during the simulation, and for the
/// discrete ones, which are piecewise constant. Integer and Boolean variables
/// are discrete, also when not declared as such.
bool hasZeroDerivative(VariableOp variableOp) {
  return variableOp.isReadOnly() || variableOp.isDiscrete() ||
         mlir::isa<IntegerType, BooleanType>(
             variableOp.getType().getElementType());
}

/// Create the zero derivative of a value of the given type.
mlir::FailureOr<mlir::Value> createZeroDerivative(mlir::OpBuilder &builder,
                                                  mlir::Location loc,
                                                  mlir::Type type) {
  auto tensorType = mlir::dyn_cast<mlir::TensorType>(type);

  if (tensorType && !tensorType.hasStaticShape()) {
    return mlir::failure();
  }

  mlir::Value zero =
      builder.create<ConstantOp>(loc, RealAttr::get(builder.getContext(), 0));

  if (!tensorType) {
    return zero;
  }

  return builder
      .create<TensorBroadcastOp>(loc, tensorType.clone(zero.getType()), zero)
      .getResult();
}

/// Listener collecting the operations created by a rewriter, in the order of
/// creation.
struct CreatedOpsListener : public mlir::OpBuilder::Listener {
  void notifyOperationInserted(mlir::Operation *op,
                               mlir::OpBuilder::InsertPoint previous) override {
    createdOps.insert(op);
  }

  llvm::SetVector<mlir::Operation *> createdOps;
};

/// Replace the derivatives of the expressions within a region with the
/// expressions computing them (chain rule), so that only the derivatives of
/// the variables are left. The derivatives of the variables that are read-only
/// or discrete are zero, while the ones of the other variables are kept as
/// derivative operations on their accesses. The derivatives of the block
/// arguments are defined by the operations owning them.
mlir::LogicalResult
expandExpressionDerivatives(mlir::Region &region, ModelOp modelOp,
                            mlir::SymbolTableCollection &symbolTables) {
  llvm::SmallVector<DerOp> derOps;
  region.walk([&](DerOp derOp) { derOps.push_back(derOp); });

  CreatedOpsListener listener;
  mlir::IRRewriter rewriter(region.getContext(), &listener);

  for (DerOp derOp : derOps) {
    llvm::SmallVector<mlir::FlatSymbolRefAttr, 3> symbols;
    llvm::SmallVector<mlir::Value, 3> indices;

    if (mlir::succeeded(getAccess(derOp.getOperand(), symbols, indices))) {
      // Already the derivative of a variable.
      continue;
    }

    ad::forward::State state;
    llvm::SmallVector<mlir::Operation *> derivedOps;
    llvm::DenseSet<mlir::Operation *> visitedOps;

    // Map the derivatives of the leaves of the expression, and collect the
    // operations to be derived in post-order.
    std::function<mlir::LogicalResult(mlir::Value)> visit =
        [&](mlir::Value value) -> mlir::LogicalResult {
      if (state.hasDerivative(value)) {
        return mlir::success();
      }

      mlir::Operation *definingOp = value.getDefiningOp();

      if (!definingOp) {
        // The derivative of a block argument is defined by the operation
        // owning it.
        auto blockArgument = mlir::cast<mlir::BlockArgument>(value);

        auto argumentsOwner = mlir::dyn_cast<BlockArgumentDerivableOpInterface>(
            blockArgument.getOwner()->getParentOp());

        if (!argumentsOwner ||
            mlir::failed(argumentsOwner.createBlockArgumentTimeDerivative(
                rewriter, symbolTables, state, blockArgument))) {
          return mlir::emitError(derOp.getLoc())
                 << "the derivative of the expression can't be computed";
        }

        return mlir::success();
      }

      llvm::SmallVector<mlir::FlatSymbolRefAttr, 3> leafSymbols;
      llvm::SmallVector<mlir::Value, 3> leafIndices;

      if (mlir::succeeded(getAccess(value, leafSymbols, leafIndices))) {
        auto variableOp = symbolTables.lookupSymbolIn<VariableOp>(
            modelOp, leafSymbols.front().getAttr());

        rewriter.setInsertionPointAfter(definingOp);

        if (variableOp && hasZeroDerivative(variableOp)) {
          auto zero =
              createZeroDerivative(rewriter, value.getLoc(), value.getType());

          if (mlir::failed(zero)) {
            return mlir::emitError(derOp.getLoc())
                   << "the derivative of the expression can't be computed";
          }

          state.mapDerivative(value, *zero);
          return mlir::success();
        }

        state.mapDerivative(value, rewriter.create<DerOp>(
                                       value.getLoc(), value.getType(), value));

        return mlir::success();
      }

      if (!visitedOps.insert(definingOp).second) {
        return mlir::success();
      }

      for (mlir::Value operand : definingOp->getOperands()) {
        if (mlir::failed(visit(operand))) {
          return mlir::failure();
        }
      }

      derivedOps.push_back(definingOp);
      return mlir::success();
    };

    if (mlir::failed(visit(derOp.getOperand()))) {
      return mlir::failure();
    }

    for (mlir::Operation *op : derivedOps) {
      auto derivableOp = mlir::dyn_cast<DerivableOpInterface>(op);

      if (!derivableOp || mlir::failed(derivableOp.createTimeDerivative(
                              rewriter, symbolTables, state, false))) {
        return mlir::emitError(derOp.getLoc())
               << "the derivative of the expression can't be computed";
      }
    }

    std::optional<mlir::Value> derivative =
        state.getDerivative(derOp.getOperand());

    if (!derivative) {
      return mlir::emitError(derOp.getLoc())
             << "the derivative of the expression can't be computed";
    }

    mlir::Value replacement = *derivative;

    if (replacement.getType() != derOp.getType()) {
      rewriter.setInsertionPoint(derOp);
      replacement =
          rewriter.create<CastOp>(derOp.getLoc(), derOp.getType(), replacement);
    }

    rewriter.replaceOp(derOp, replacement);
  }

  // Erase the created operations that are not used, such as the derivatives of
  // the variables appearing only within operations with a zero derivative.
  for (mlir::Operation *op : llvm::reverse(listener.createdOps)) {
    if (op->use_empty() &&
        (mlir::isa<DerOp>(op) || mlir::isOpTriviallyDead(op))) {
      rewriter.eraseOp(op);
    }
  }

  return mlir::success();
}
} // namespace

mlir::LogicalResult
DerivativesMaterializationPass::processModelOp(ModelOp modelOp) {
  mlir::SymbolTableCollection symbolTables;
  mlir::LockedSymbolTableCollection lockedSymbolTables(symbolTables);

  llvm::SmallVector<EquationInstanceOp> equationInstanceOps;
  llvm::SmallVector<AlgorithmOp> algorithmOps;

  modelOp.collectInitialEquations(equationInstanceOps);
  modelOp.collectDynamicEquations(equationInstanceOps);

  modelOp.collectInitialAlgorithms(algorithmOps);
  modelOp.collectDynamicAlgorithms(algorithmOps);

  // Apply the chain rule to the derivatives of the expressions. The templates
  // may be shared by multiple equation instances, and are thus processed once.
  llvm::SetVector<EquationTemplateOp> uniqueEquationTemplateOps;

  for (EquationInstanceOp equationInstanceOp : equationInstanceOps) {
    uniqueEquationTemplateOps.insert(equationInstanceOp.getTemplate());
  }

  for (EquationTemplateOp equationTemplateOp : uniqueEquationTemplateOps) {
    if (mlir::failed(expandExpressionDerivatives(
            equationTemplateOp.getBodyRegion(), modelOp, symbolTables))) {
      return mlir::failure();
    }
  }

  for (AlgorithmOp algorithmOp : algorithmOps) {
    if (mlir::failed(expandExpressionDerivatives(algorithmOp.getBodyRegion(),
                                                 modelOp, symbolTables))) {
      return mlir::failure();
    }
  }

  // Collect the derived indices. Each equation and algorithm is analyzed in
  // parallel and writes its results into its own slot. The slots are then
  // merged sequentially, so that the outcome does not depend on the
  // scheduling of the threads.
  llvm::SmallVector<DerivedIndicesList> equationsDerivedIndices(
      equationInstanceOps.size());

  llvm::SmallVector<DerivedIndicesList> algorithmsDerivedIndices(
      algorithmOps.size());

  if (mlir::failed(mlir::failableParallelForEachN(
          &getContext(), 0, equationInstanceOps.size(), [&](size_t i) {
            return collectDerivedIndices(modelOp, lockedSymbolTables,
                                         equationsDerivedIndices[i],
                                         equationInstanceOps[i]);
          }))) {
    return mlir::failure();
  }

  if (mlir::failed(mlir::failableParallelForEachN(
          &getContext(), 0, algorithmOps.size(), [&](size_t i) {
            return collectDerivedIndices(modelOp, lockedSymbolTables,
                                         algorithmsDerivedIndices[i],
                                         algorithmOps[i]);
          }))) {
    return mlir::failure();
  }

  llvm::SetVector<mlir::SymbolRefAttr> newDifferentialVariables;
  DerivativesMap &derivativesMap = modelOp.getProperties().derivativesMap;

  for (auto *slots : {&equationsDerivedIndices, &algorithmsDerivedIndices}) {
    for (DerivedIndicesList &slot : *slots) {
      for (auto &[variable, indices] : slot) {
        newDifferentialVariables.insert(variable);
        derivativesMap.addDerivedIndices(variable, std::move(indices));
      }
    }
  }

  // Create the derivative variables.
  if (mlir::failed(createDerivativeVariables(
          modelOp, symbolTables, derivativesMap, newDifferentialVariables))) {
    return mlir::failure();
  }

  // Replace the derivative operations.
  LockedDerivativesMap lockedDerivativesMap(derivativesMap);
  llvm::SmallVector<EquationTemplateOp> equationTemplateOps;

  for (EquationInstanceOp equationInstanceOp : equationInstanceOps) {
    equationTemplateOps.push_back(equationInstanceOp.getTemplate());
  }

  if (mlir::failed(mlir::failableParallelForEach(
          &getContext(), equationTemplateOps, [&](EquationTemplateOp equation) {
            return ::removeDerOps(equation.getBodyRegion(), modelOp,
                                  lockedSymbolTables, lockedDerivativesMap);
          }))) {
    return mlir::failure();
  }

  if (mlir::failed(mlir::failableParallelForEach(
          &getContext(), algorithmOps, [&](AlgorithmOp algorithmOp) {
            return ::removeDerOps(algorithmOp.getBodyRegion(), modelOp,
                                  lockedSymbolTables, lockedDerivativesMap);
          }))) {
    return mlir::failure();
  }

  return mlir::success();
}

namespace {
mlir::LogicalResult getShape(llvm::SmallVectorImpl<int64_t> &shape,
                             ModelOp modelOp,
                             mlir::SymbolTableCollection &symbolTables,
                             mlir::SymbolRefAttr variable) {
  auto moduleOp = modelOp->getParentOfType<mlir::ModuleOp>();

  auto variableOp = symbolTables.lookupSymbolIn<VariableOp>(
      modelOp, variable.getRootReference());

  if (!variableOp) {
    return mlir::failure();
  }

  auto variableShape = variableOp.getType().getShape();
  shape.append(variableShape.begin(), variableShape.end());

  for (mlir::FlatSymbolRefAttr component : variable.getNestedReferences()) {
    assert(mlir::isa<RecordType>(variableOp.getType().unwrap()));

    auto recordOp = mlir::cast<RecordOp>(
        mlir::cast<RecordType>(variableOp.getType().unwrap())
            .getRecordOp(symbolTables, moduleOp));

    variableOp =
        symbolTables.lookupSymbolIn<VariableOp>(recordOp, component.getAttr());

    if (!variableOp) {
      return mlir::failure();
    }

    auto componentShape = variableOp.getType().getShape();
    shape.append(componentShape.begin(), componentShape.end());
  }

  return mlir::success();
}

IndexSet shapeToIndexSet(llvm::ArrayRef<int64_t> shape) {
  if (shape.empty()) {
    // Scalar variable.
    return {};
  }

  IndexSet result;
  llvm::SmallVector<Range, 3> ranges;

  for (int64_t dimension : shape) {
    ranges.push_back(Range(0, dimension));
  }

  result += MultidimensionalRange(std::move(ranges));
  return result;
}

void collectDerOps(
    llvm::SmallVectorImpl<std::pair<DerOp, EquationPath>> &result,
    mlir::Value value, const EquationPath &path) {
  if (auto definingOp = value.getDefiningOp()) {
    if (auto derOp = mlir::dyn_cast<DerOp>(definingOp)) {
      result.emplace_back(derOp, path);
    } else {
      for (unsigned int i = 0, e = definingOp->getNumOperands(); i < e; ++i) {
        collectDerOps(result, definingOp->getOperand(i), path + i);
      }
    }
  }
}

void collectDerOps(
    llvm::SmallVectorImpl<std::pair<DerOp, EquationPath>> &result,
    EquationTemplateOp equationTemplateOp) {
  auto equationSidesOp = mlir::cast<EquationSidesOp>(
      equationTemplateOp.getBody()->getTerminator());

  auto lhsValues = equationSidesOp.getLhsValues();
  auto rhsValues = equationSidesOp.getRhsValues();

  // Left-hand side of the equation.
  for (size_t i = 0, e = lhsValues.size(); i < e; ++i) {
    collectDerOps(result, lhsValues[i], EquationPath(EquationPath::LEFT, i));
  }

  // Right-hand side of the equation.
  for (size_t i = 0, e = rhsValues.size(); i < e; ++i) {
    collectDerOps(result, rhsValues[i], EquationPath(EquationPath::RIGHT, i));
  }
}
} // namespace

mlir::LogicalResult DerivativesMaterializationPass::collectDerivedIndices(
    ModelOp modelOp, mlir::SymbolTableCollection &symbolTables,
    DerivedIndicesList &result, EquationInstanceOp equationInstanceOp) const {
  EquationTemplateOp equationTemplateOp = equationInstanceOp.getTemplate();

  llvm::SmallVector<std::pair<DerOp, EquationPath>> derOps;
  collectDerOps(derOps, equationTemplateOp);

  for (const auto &derOp : derOps) {
    {
      DerOp op = derOp.first;
      llvm::SmallVector<mlir::FlatSymbolRefAttr, 3> symbols;
      llvm::SmallVector<mlir::Value, 3> indices;

      if (mlir::failed(getAccess(op.getOperand(), symbols, indices))) {
        mlir::emitError(op.getLoc())
            << "the derivative of an expression is not supported, only the "
               "ones of variables";

        return mlir::failure();
      }
    }

    llvm::SmallVector<VariableAccess, 1> accesses;

    {
      auto access =
          equationTemplateOp.getAccessAtPath(symbolTables, derOp.second + 0);

      if (!access) {
        return mlir::failure();
      }

      accesses.push_back(std::move(*access));
    }

    for (const VariableAccess &access : accesses) {
      llvm::SmallVector<int64_t, 3> variableShape;

      if (mlir::failed(getShape(variableShape, modelOp, symbolTables,
                                access.getVariable()))) {
        return mlir::failure();
      }

      const AccessFunction &accessFunction = access.getAccessFunction();

      IndexSet derivedIndices;

      if (accessFunction.getNumOfResults() != 0) {
        derivedIndices =
            accessFunction.map(equationInstanceOp.getProperties().indices);
      }

      size_t derivedIndicesRank = derivedIndices.rank();
      size_t variableIndicesRank = variableShape.size();

      if (derivedIndicesRank < variableIndicesRank) {
        llvm::SmallVector<Range, 3> extraDimensions;

        for (size_t i = derivedIndicesRank; i < variableIndicesRank; ++i) {
          extraDimensions.push_back(Range(0, variableShape[i]));
        }

        if (derivedIndices.empty()) {
          derivedIndices = {MultidimensionalRange(extraDimensions)};
        } else {
          derivedIndices = derivedIndices.append(
              IndexSet(MultidimensionalRange(extraDimensions)));
        }
      }

      // Add the derived indices.
      result.emplace_back(access.getVariable(), std::move(derivedIndices));
    }
  }

  return mlir::success();
}

mlir::LogicalResult DerivativesMaterializationPass::collectDerivedIndices(
    ModelOp modelOp, mlir::SymbolTableCollection &symbolTableCollection,
    DerivedIndicesList &result, AlgorithmOp algorithmOp) const {
  return collectDerivedIndicesInAlgorithmRegion(
      modelOp, symbolTableCollection, result, algorithmOp.getBodyRegion());
}

mlir::LogicalResult
DerivativesMaterializationPass::collectDerivedIndicesInAlgorithmRegion(
    ModelOp modelOp, mlir::SymbolTableCollection &symbolTableCollection,
    DerivedIndicesList &result, mlir::Region &region) const {
  llvm::SmallVector<DerOp> derOps;

  region.walk([&](DerOp derOp) { derOps.push_back(derOp); });

  for (DerOp derOp : derOps) {
    llvm::SmallVector<mlir::FlatSymbolRefAttr, 3> symbols;
    llvm::SmallVector<mlir::Value, 3> indices;

    if (mlir::failed(getAccess(derOp.getOperand(), symbols, indices))) {
      mlir::emitError(derOp.getLoc())
          << "Can't obtain the access to the variable";
      return mlir::failure();
    }

    mlir::SymbolRefAttr variable = getSymbolRefFromPath(symbols);
    llvm::SmallVector<int64_t, 3> variableShape;

    if (mlir::failed(getShape(variableShape, modelOp, symbolTableCollection,
                              variable))) {
      return mlir::failure();
    }

    // Add the derived indices.
    result.emplace_back(variable, shapeToIndexSet(variableShape));
  }

  return mlir::success();
}

namespace {
std::string getDerivativeName(mlir::SymbolRefAttr variableName) {
  std::string result = "der_" + variableName.getRootReference().str();

  for (mlir::FlatSymbolRefAttr component : variableName.getNestedReferences()) {
    result += "." + component.getValue().str();
  }

  return result;
}
} // namespace

mlir::LogicalResult DerivativesMaterializationPass::createDerivativeVariables(
    ModelOp modelOp, mlir::SymbolTableCollection &symbolTableCollection,
    DerivativesMap &derivativesMap,
    const llvm::SetVector<mlir::SymbolRefAttr> &newDifferentialVariables) {
  mlir::OpBuilder builder(modelOp);
  builder.setInsertionPointToEnd(modelOp.getBody());

  mlir::SymbolTable &symbolTable =
      symbolTableCollection.getSymbolTable(modelOp);

  // Add the new attributes.
  for (mlir::SymbolRefAttr variable : newDifferentialVariables) {
    // If the derivative map contains the derivative, a variable already exists.
    if (derivativesMap.getDerivative(variable).has_value()) {
      continue;
    }

    llvm::SmallVector<int64_t, 3> variableShape;

    if (mlir::failed(getShape(variableShape, modelOp, symbolTableCollection,
                              variable))) {
      return mlir::failure();
    }

    auto derVariableOp = builder.create<VariableOp>(
        modelOp.getLoc(), getDerivativeName(variable),
        VariableType::get(variableShape, RealType::get(builder.getContext()),
                          VariabilityProperty::none, IOProperty::none));

    symbolTable.insert(derVariableOp, modelOp.getBody()->end());
    auto derivative = mlir::SymbolRefAttr::get(derVariableOp.getSymNameAttr());
    derivativesMap.setDerivative(variable, derivative);
  }

  return mlir::success();
}

namespace mlir::bmodelica {
std::unique_ptr<mlir::Pass> createDerivativesMaterializationPass() {
  return std::make_unique<DerivativesMaterializationPass>();
}
} // namespace mlir::bmodelica
