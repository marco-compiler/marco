#include "marco/Codegen/Conversion/BaseModelicaToRuntime/BaseModelicaToRuntime.h"
#include "marco/Dialect/BaseModelica/IR/Dialect.h"
#include "marco/Dialect/Runtime/IR/Dialect.h"
#include "marco/VariableFilter/VariableFilter.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"

namespace mlir {
#define GEN_PASS_DEF_BASEMODELICATORUNTIMECONVERSIONPASS
#include "marco/Codegen/Conversion/Passes.h.inc"
} // namespace mlir

using namespace ::mlir::bmodelica;

namespace {
class BaseModelicaToRuntimeConversionPass
    : public mlir::impl::BaseModelicaToRuntimeConversionPassBase<
          BaseModelicaToRuntimeConversionPass> {
public:
  using BaseModelicaToRuntimeConversionPassBase<
      BaseModelicaToRuntimeConversionPass>::
      BaseModelicaToRuntimeConversionPassBase;

  void runOnOperation() override;

private:
  mlir::LogicalResult emitExperimentFunctions(mlir::OpBuilder &builder,
                                              mlir::ModuleOp moduleOp);

  mlir::LogicalResult addMissingRuntimeFunctions(mlir::OpBuilder &builder,
                                                 mlir::ModuleOp moduleOp);

  mlir::LogicalResult
  processModelOp(mlir::RewriterBase &rewriter,
                 mlir::SymbolTableCollection &symbolTableCollection,
                 mlir::ModuleOp moduleOp, ModelOp modelOp);

  mlir::LogicalResult
  convertSchedules(mlir::RewriterBase &rewriter,
                   mlir::SymbolTableCollection &symbolTableCollection,
                   mlir::ModuleOp moduleOp, ModelOp modelOp);

  mlir::LogicalResult convertScheduleBodyOp(mlir::RewriterBase &rewriter,
                                            mlir::IRMapping &mapping,
                                            mlir::Operation *op);

  mlir::LogicalResult convertScheduleBodyOp(mlir::RewriterBase &rewriter,
                                            mlir::IRMapping &mapping,
                                            InitialOp op);

  mlir::LogicalResult convertScheduleBodyOp(mlir::RewriterBase &rewriter,
                                            mlir::IRMapping &mapping,
                                            DynamicOp op);

  mlir::LogicalResult convertScheduleBodyOp(mlir::RewriterBase &rewriter,
                                            mlir::IRMapping &mapping,
                                            ParallelScheduleBlocksOp op);

  mlir::LogicalResult convertScheduleBodyOp(mlir::RewriterBase &rewriter,
                                            mlir::IRMapping &mapping,
                                            ScheduleBlockOp op);

  mlir::LogicalResult createModelNameOp(mlir::OpBuilder &builder,
                                        mlir::ModuleOp moduleOp,
                                        ModelOp modelOp);

  mlir::LogicalResult
  createNumOfVariablesOp(mlir::OpBuilder &builder, mlir::ModuleOp moduleOp,
                         ModelOp modelOp, llvm::ArrayRef<VariableOp> variables);

  mlir::LogicalResult
  createVariableNamesOp(mlir::OpBuilder &builder, mlir::ModuleOp moduleOp,
                        ModelOp modelOp, llvm::ArrayRef<VariableOp> variables);

  mlir::LogicalResult
  createVariableRanksOp(mlir::OpBuilder &builder, mlir::ModuleOp moduleOp,
                        ModelOp modelOp, llvm::ArrayRef<VariableOp> variables);

  mlir::LogicalResult
  createPrintableIndicesOp(mlir::OpBuilder &builder, mlir::ModuleOp moduleOp,
                           ModelOp modelOp,
                           llvm::ArrayRef<VariableOp> variables,
                           const marco::VariableFilter &variablesFilter);

  mlir::LogicalResult
  createDerivativesMapOp(mlir::OpBuilder &builder, mlir::ModuleOp moduleOp,
                         ModelOp modelOp, llvm::ArrayRef<VariableOp> variables);

  mlir::LogicalResult
  createVariableGetters(mlir::OpBuilder &builder, mlir::ModuleOp moduleOp,
                        ModelOp modelOp, llvm::ArrayRef<VariableOp> variables);

  /// Create the function that is called before starting the simulation.
  mlir::LogicalResult
  createInitFunction(mlir::RewriterBase &rewriter,
                     mlir::SymbolTableCollection &symbolTableCollection,
                     mlir::ModuleOp moduleOp, ModelOp modelOp,
                     llvm::ArrayRef<VariableOp> variables);

  /// Create the function that is called when the simulation has finished.
  mlir::LogicalResult createDeinitFunction(mlir::OpBuilder &builder,
                                           mlir::ModuleOp moduleOp,
                                           ModelOp modelOp);

  mlir::LogicalResult
  declareGlobalVariables(mlir::OpBuilder &builder,
                         mlir::SymbolTableCollection &symbolTableCollection,
                         mlir::ModuleOp moduleOp,
                         llvm::ArrayRef<VariableOp> variables,
                         llvm::StringMap<GlobalVariableOp> &globalVariablesMap);

  mlir::LogicalResult convertQualifiedVariableAccesses(
      mlir::SymbolTableCollection &symbolTables, mlir::ModuleOp moduleOp,
      ModelOp modelOp, llvm::StringMap<GlobalVariableOp> &globalVariablesMap);

  GlobalVariableOp
  declareTimeVariable(mlir::OpBuilder &builder, mlir::ModuleOp moduleOp,
                      mlir::SymbolTableCollection &symbolTableCollection);

  mlir::LogicalResult
  createTimeGetterOp(mlir::OpBuilder &builder, mlir::ModuleOp moduleOp,
                     mlir::SymbolTableCollection &symbolTableCollection,
                     GlobalVariableOp timeVariableOp);

  mlir::LogicalResult
  createTimeSetterOp(mlir::OpBuilder &builder, mlir::ModuleOp moduleOp,
                     mlir::SymbolTableCollection &symbolTableCollection,
                     GlobalVariableOp timeVariableOp);

  mlir::LogicalResult convertTimeOp(mlir::ModuleOp moduleOp);
};
} // namespace

void BaseModelicaToRuntimeConversionPass::runOnOperation() {
  mlir::ModuleOp moduleOp = getOperation();
  mlir::IRRewriter rewriter(&getContext());
  mlir::SymbolTableCollection symbolTableCollection;

  if (mlir::failed(emitExperimentFunctions(rewriter, moduleOp))) {
    return signalPassFailure();
  }

  if (mlir::failed(addMissingRuntimeFunctions(rewriter, moduleOp))) {
    return signalPassFailure();
  }

  llvm::SmallVector<ModelOp> modelOps;

  moduleOp.walk([&](ModelOp modelOp) { modelOps.push_back(modelOp); });

  if (modelOps.empty()) {
    moduleOp.emitError() << "no model found";
    return signalPassFailure();
  }

  if (modelOps.size() > 1) {
    moduleOp.emitError() << "more than one model found";
    return signalPassFailure();
  }

  if (mlir::failed(processModelOp(rewriter, symbolTableCollection, moduleOp,
                                  modelOps[0]))) {
    return signalPassFailure();
  }

  mlir::Operation *parentSymbolTable =
      modelOps[0]->getParentWithTrait<mlir::OpTrait::SymbolTable>();

  symbolTableCollection.getSymbolTable(parentSymbolTable).remove(modelOps[0]);
  symbolTableCollection.invalidateSymbolTable(modelOps[0]);
  rewriter.eraseOp(modelOps[0]);

  // Declare the time variable.
  GlobalVariableOp timeVariableOp =
      declareTimeVariable(rewriter, moduleOp, symbolTableCollection);

  if (!timeVariableOp) {
    return signalPassFailure();
  }

  // Declare the time getter.
  if (mlir::failed(createTimeGetterOp(rewriter, moduleOp, symbolTableCollection,
                                      timeVariableOp))) {
    return signalPassFailure();
  }

  // Declare the time setter.
  if (mlir::failed(createTimeSetterOp(rewriter, moduleOp, symbolTableCollection,
                                      timeVariableOp))) {
    return signalPassFailure();
  }

  // Convert the time operation.
  if (mlir::failed(convertTimeOp(moduleOp))) {
    return signalPassFailure();
  }
}

mlir::LogicalResult
BaseModelicaToRuntimeConversionPass::emitExperimentFunctions(
    mlir::OpBuilder &builder, mlir::ModuleOp moduleOp) {
  mlir::OpBuilder::InsertionGuard guard(builder);

  std::optional<mlir::FloatAttr> startTime, endTime;
  for (auto &op : moduleOp.getOps()) {
    if (auto modelOp = mlir::dyn_cast<ModelOp>(op)) {
      if (auto startTimeInner = modelOp->getAttrOfType<mlir::FloatAttr>(
              modelOp.getExperimentStartTimeAttrName())) {
        startTime = startTimeInner;
      }
      if (auto endTimeInner = modelOp->getAttrOfType<mlir::FloatAttr>(
              modelOp.getExperimentEndTimeAttrName())) {
        endTime = endTimeInner;
      }
    }
  }

  builder.setInsertionPointToEnd(moduleOp.getBody());
  builder.create<mlir::runtime::StartTimeOp>(moduleOp->getLoc(),
                                             startTime ? *startTime : nullptr);

  builder.setInsertionPointToEnd(moduleOp.getBody());
  builder.create<mlir::runtime::EndTimeOp>(moduleOp->getLoc(),
                                           endTime ? *endTime : nullptr);

  return mlir::success();
}

mlir::LogicalResult
BaseModelicaToRuntimeConversionPass::addMissingRuntimeFunctions(
    mlir::OpBuilder &builder, mlir::ModuleOp moduleOp) {
  mlir::OpBuilder::InsertionGuard guard(builder);

  size_t numOfICModelBeginOps = 0, numOfICModelEndOps = 0;
  size_t numOfDynamicModelBeginOps = 0, numOfDynamicModelEndOps = 0;

  for (auto &op : moduleOp.getOps()) {
    if (mlir::isa<mlir::runtime::ICModelBeginOp>(op)) {
      ++numOfICModelBeginOps;
    } else if (mlir::isa<mlir::runtime::ICModelEndOp>(op)) {
      ++numOfICModelEndOps;
    } else if (mlir::isa<mlir::runtime::DynamicModelBeginOp>(op)) {
      ++numOfDynamicModelBeginOps;
    } else if (mlir::isa<mlir::runtime::DynamicModelEndOp>(op)) {
      ++numOfDynamicModelEndOps;
    }
  }

  if (numOfICModelBeginOps == 0) {
    builder.setInsertionPointToEnd(moduleOp.getBody());

    auto op = builder.create<mlir::runtime::ICModelBeginOp>(moduleOp.getLoc());

    builder.createBlock(&op.getBodyRegion());
  }

  if (numOfICModelEndOps == 0) {
    builder.setInsertionPointToEnd(moduleOp.getBody());

    auto op = builder.create<mlir::runtime::ICModelEndOp>(moduleOp.getLoc());

    builder.createBlock(&op.getBodyRegion());
  }

  if (numOfDynamicModelBeginOps == 0) {
    builder.setInsertionPointToEnd(moduleOp.getBody());

    auto op =
        builder.create<mlir::runtime::DynamicModelBeginOp>(moduleOp.getLoc());

    builder.createBlock(&op.getBodyRegion());
  }

  if (numOfDynamicModelEndOps == 0) {
    builder.setInsertionPointToEnd(moduleOp.getBody());

    auto op =
        builder.create<mlir::runtime::DynamicModelEndOp>(moduleOp.getLoc());

    builder.createBlock(&op.getBodyRegion());
  }

  return mlir::success();
}

mlir::LogicalResult BaseModelicaToRuntimeConversionPass::processModelOp(
    mlir::RewriterBase &rewriter,
    mlir::SymbolTableCollection &symbolTableCollection, mlir::ModuleOp moduleOp,
    ModelOp modelOp) {
  llvm::SmallVector<VariableOp> variables;
  modelOp.collectVariables(variables);

  if (mlir::failed(convertSchedules(rewriter, symbolTableCollection, moduleOp,
                                    modelOp))) {
    return mlir::failure();
  }

  if (mlir::failed(createModelNameOp(rewriter, moduleOp, modelOp))) {
    return mlir::failure();
  }

  if (mlir::failed(
          createNumOfVariablesOp(rewriter, moduleOp, modelOp, variables))) {
    return mlir::failure();
  }

  if (mlir::failed(
          createVariableNamesOp(rewriter, moduleOp, modelOp, variables))) {
    return mlir::failure();
  }

  if (mlir::failed(
          createVariableRanksOp(rewriter, moduleOp, modelOp, variables))) {
    return mlir::failure();
  }

  auto expectedVariablesFilter =
      marco::VariableFilter::fromString(variableFilter);

  std::unique_ptr<marco::VariableFilter> variablesFilterInstance;

  if (!expectedVariablesFilter) {
    getOperation().emitWarning(
        "Invalid variables filter string. No filtering will take place.");

    variablesFilterInstance = std::make_unique<marco::VariableFilter>();
  } else {
    variablesFilterInstance = std::make_unique<marco::VariableFilter>(
        std::move(*expectedVariablesFilter));
  }

  if (mlir::failed(createPrintableIndicesOp(
          rewriter, moduleOp, modelOp, variables, *variablesFilterInstance))) {
    return mlir::failure();
  }

  if (mlir::failed(
          createDerivativesMapOp(rewriter, moduleOp, modelOp, variables))) {
    return mlir::failure();
  }

  if (mlir::failed(
          createVariableGetters(rewriter, moduleOp, modelOp, variables))) {
    return mlir::failure();
  }

  if (mlir::failed(createInitFunction(rewriter, symbolTableCollection, moduleOp,
                                      modelOp, variables))) {
    return mlir::failure();
  }

  if (mlir::failed(createDeinitFunction(rewriter, moduleOp, modelOp))) {
    return mlir::failure();
  }

  llvm::StringMap<GlobalVariableOp> globalVariablesMap;

  if (mlir::failed(declareGlobalVariables(rewriter, symbolTableCollection,
                                          moduleOp, variables,
                                          globalVariablesMap))) {
    return mlir::failure();
  }

  if (mlir::failed(convertQualifiedVariableAccesses(
          symbolTableCollection, moduleOp, modelOp, globalVariablesMap))) {
    return mlir::failure();
  }

  return mlir::success();
}

static std::string flattenScheduleName(mlir::SymbolRefAttr name) {
  std::string result = name.getRootReference().str();

  for (mlir::FlatSymbolRefAttr nestedRef : name.getNestedReferences()) {
    result += "_" + nestedRef.getValue().str();
  }

  return result;
}

mlir::LogicalResult BaseModelicaToRuntimeConversionPass::convertSchedules(
    mlir::RewriterBase &rewriter,
    mlir::SymbolTableCollection &symbolTableCollection, mlir::ModuleOp moduleOp,
    ModelOp modelOp) {
  mlir::OpBuilder::InsertionGuard guard(rewriter);
  llvm::MapVector<ScheduleOp, llvm::SmallVector<RunScheduleOp, 1>> schedules;

  moduleOp.walk([&](RunScheduleOp runScheduleOp) {
    ScheduleOp scheduleOp = runScheduleOp.getScheduleOp(symbolTableCollection);
    schedules[scheduleOp].push_back(runScheduleOp);
  });

  for (const auto &entry : schedules) {
    ScheduleOp scheduleOp = entry.first;
    auto qualifiedName = getSymbolRefFromRoot(scheduleOp);

    rewriter.setInsertionPointToEnd(moduleOp.getBody());

    auto funcOp = rewriter.create<mlir::func::FuncOp>(
        scheduleOp.getLoc(), flattenScheduleName(qualifiedName),
        rewriter.getFunctionType({}, {}));

    symbolTableCollection.getSymbolTable(moduleOp).insert(funcOp);
    mlir::Block *entryBlock = funcOp.addEntryBlock();
    rewriter.setInsertionPointToStart(entryBlock);

    mlir::IRMapping mapping;

    for (auto &nestedOp : scheduleOp.getOps()) {
      if (mlir::failed(convertScheduleBodyOp(rewriter, mapping, &nestedOp))) {
        return mlir::failure();
      }
    }

    rewriter.create<mlir::func::ReturnOp>(scheduleOp.getLoc());

    for (RunScheduleOp runScheduleOp : schedules[scheduleOp]) {
      rewriter.setInsertionPoint(runScheduleOp);
      rewriter.replaceOpWithNewOp<mlir::func::CallOp>(runScheduleOp, funcOp);
    }

    symbolTableCollection.getSymbolTable(modelOp).remove(scheduleOp);
    rewriter.eraseOp(scheduleOp);
  }

  return mlir::success();
}

mlir::LogicalResult BaseModelicaToRuntimeConversionPass::convertScheduleBodyOp(
    mlir::RewriterBase &rewriter, mlir::IRMapping &mapping, InitialOp op) {
  for (auto &nestedOp : op.getOps()) {
    if (auto parallelScheduleBlocksOp =
            mlir::dyn_cast<ParallelScheduleBlocksOp>(nestedOp)) {
      if (mlir::failed(convertScheduleBodyOp(rewriter, mapping,
                                             parallelScheduleBlocksOp))) {
        return mlir::failure();
      }

      continue;
    }

    if (auto scheduleBlockOp = mlir::dyn_cast<ScheduleBlockOp>(nestedOp)) {
      if (mlir::failed(
              convertScheduleBodyOp(rewriter, mapping, scheduleBlockOp))) {
        return mlir::failure();
      }

      continue;
    }

    rewriter.clone(nestedOp, mapping);
  }

  return mlir::success();
}

mlir::LogicalResult BaseModelicaToRuntimeConversionPass::convertScheduleBodyOp(
    mlir::RewriterBase &rewriter, mlir::IRMapping &mapping, DynamicOp op) {
  for (auto &nestedOp : op.getOps()) {
    if (auto parallelScheduleBlocksOp =
            mlir::dyn_cast<ParallelScheduleBlocksOp>(nestedOp)) {
      if (mlir::failed(convertScheduleBodyOp(rewriter, mapping,
                                             parallelScheduleBlocksOp))) {
        return mlir::failure();
      }

      continue;
    }

    if (auto scheduleBlockOp = mlir::dyn_cast<ScheduleBlockOp>(nestedOp)) {
      if (mlir::failed(
              convertScheduleBodyOp(rewriter, mapping, scheduleBlockOp))) {
        return mlir::failure();
      }

      continue;
    }

    rewriter.clone(nestedOp, mapping);
  }

  return mlir::success();
}

mlir::LogicalResult BaseModelicaToRuntimeConversionPass::convertScheduleBodyOp(
    mlir::RewriterBase &rewriter, mlir::IRMapping &mapping,
    mlir::Operation *op) {
  if (auto initialOp = mlir::dyn_cast<InitialOp>(op)) {
    return convertScheduleBodyOp(rewriter, mapping, initialOp);
  }

  if (auto dynamicOp = mlir::dyn_cast<DynamicOp>(op)) {
    return convertScheduleBodyOp(rewriter, mapping, dynamicOp);
  }

  rewriter.clone(*op, mapping);
  return mlir::success();
}

mlir::LogicalResult BaseModelicaToRuntimeConversionPass::convertScheduleBodyOp(
    mlir::RewriterBase &rewriter, mlir::IRMapping &mapping,
    ParallelScheduleBlocksOp op) {
  for (auto &nestedOp : op.getOps()) {
    if (auto scheduleBlockOp = mlir::dyn_cast<ScheduleBlockOp>(nestedOp)) {
      if (mlir::failed(
              convertScheduleBodyOp(rewriter, mapping, scheduleBlockOp))) {
        return mlir::failure();
      }

      continue;
    }

    rewriter.clone(nestedOp, mapping);
  }

  return mlir::success();
}

mlir::LogicalResult BaseModelicaToRuntimeConversionPass::convertScheduleBodyOp(
    mlir::RewriterBase &rewriter, mlir::IRMapping &mapping,
    ScheduleBlockOp op) {
  for (auto &nestedOp : op.getOps()) {
    rewriter.clone(nestedOp, mapping);
  }

  return mlir::success();
}

mlir::LogicalResult BaseModelicaToRuntimeConversionPass::createModelNameOp(
    mlir::OpBuilder &builder, mlir::ModuleOp moduleOp, ModelOp modelOp) {
  mlir::OpBuilder::InsertionGuard guard(builder);
  builder.setInsertionPointToEnd(moduleOp.getBody());

  builder.create<mlir::runtime::ModelNameOp>(modelOp.getLoc(),
                                             modelOp.getSymName());

  return mlir::success();
}

mlir::LogicalResult BaseModelicaToRuntimeConversionPass::createNumOfVariablesOp(
    mlir::OpBuilder &builder, mlir::ModuleOp moduleOp, ModelOp modelOp,
    llvm::ArrayRef<VariableOp> variables) {
  mlir::OpBuilder::InsertionGuard guard(builder);
  builder.setInsertionPointToEnd(moduleOp.getBody());

  size_t numOfVariables = llvm::count_if(variables, [](VariableOp variable) {
    return !isReservedVariable(variable.getSymName());
  });

  builder.create<mlir::runtime::NumberOfVariablesOp>(
      modelOp.getLoc(),
      builder.getI64IntegerAttr(static_cast<int64_t>(numOfVariables)));

  return mlir::success();
}

mlir::LogicalResult BaseModelicaToRuntimeConversionPass::createVariableNamesOp(
    mlir::OpBuilder &builder, mlir::ModuleOp moduleOp, ModelOp modelOp,
    llvm::ArrayRef<VariableOp> variables) {
  mlir::OpBuilder::InsertionGuard guard(builder);
  builder.setInsertionPointToEnd(moduleOp.getBody());

  llvm::SmallVector<mlir::Attribute> names;

  for (VariableOp variable : variables) {
    if (isReservedVariable(variable.getSymName())) {
      continue;
    }

    names.push_back(builder.getStringAttr(variable.getSymName()));
  }

  builder.create<mlir::runtime::VariableNamesOp>(modelOp.getLoc(),
                                                 builder.getArrayAttr(names));

  return mlir::success();
}

mlir::LogicalResult BaseModelicaToRuntimeConversionPass::createVariableRanksOp(
    mlir::OpBuilder &builder, mlir::ModuleOp moduleOp, ModelOp modelOp,
    llvm::ArrayRef<VariableOp> variables) {
  mlir::OpBuilder::InsertionGuard guard(builder);
  builder.setInsertionPointToEnd(moduleOp.getBody());

  llvm::SmallVector<int64_t> ranks;

  for (VariableOp variable : variables) {
    if (isReservedVariable(variable.getSymName())) {
      continue;
    }

    VariableType variableType = variable.getType();
    ranks.push_back(variableType.getRank());
  }

  builder.create<mlir::runtime::VariableRanksOp>(
      modelOp.getLoc(), builder.getI64ArrayAttr(ranks));

  return mlir::success();
}

static IndexSet
getPrintableIndices(VariableType variableType,
                    llvm::ArrayRef<marco::VariableFilter::Filter> filters) {
  assert(!variableType.isScalar());
  IndexSet result;

  for (const auto &filter : filters) {
    if (!filter.isVisible()) {
      continue;
    }

    auto filterRanges = filter.getRanges();
    llvm::SmallVector<Range, 3> ranges;

    assert(variableType.hasStaticShape());

    assert(static_cast<int64_t>(filterRanges.size()) == variableType.getRank());

    for (const auto &range : llvm::enumerate(filterRanges)) {
      // In Modelica, arrays are 1-based. If present, we need to lower by 1 the
      // value given by the variable filter.

      auto lowerBound =
          range.value().hasLowerBound() ? range.value().getLowerBound() - 1 : 0;

      auto upperBound = range.value().hasUpperBound()
                            ? range.value().getUpperBound()
                            : variableType.getShape()[range.index()];

      ranges.emplace_back(lowerBound, upperBound);
    }

    result += MultidimensionalRange(std::move(ranges));
  }

  return std::move(result);
}

mlir::LogicalResult
BaseModelicaToRuntimeConversionPass::createPrintableIndicesOp(
    mlir::OpBuilder &builder, mlir::ModuleOp moduleOp, ModelOp modelOp,
    llvm::ArrayRef<VariableOp> variables,
    const marco::VariableFilter &variablesFilter) {
  mlir::OpBuilder::InsertionGuard guard(builder);
  builder.setInsertionPointToEnd(moduleOp.getBody());

  auto getFlatName = [](mlir::SymbolRefAttr symbolRef) -> std::string {
    std::string result = symbolRef.getRootReference().str();

    for (mlir::FlatSymbolRefAttr nested : symbolRef.getNestedReferences()) {
      result += "." + nested.getValue().str();
    }

    return result;
  };

  const DerivativesMap &derivativesMap = modelOp.getProperties().derivativesMap;

  mlir::runtime::PrintableIndicesList printableIndicesList;

  for (VariableOp variableOp : variables) {
    if (isReservedVariable(variableOp.getSymName())) {
      continue;
    }

    VariableType variableType = variableOp.getType();
    std::vector<marco::VariableFilter::Filter> filters;

    if (auto stateName = derivativesMap.getDerivedVariable(
            mlir::FlatSymbolRefAttr::get(variableOp.getSymNameAttr()))) {
      // Derivative variable.
      filters = variablesFilter.getVariableDerInfo(getFlatName(*stateName),
                                                   variableType.getRank());

    } else {
      // Non-derivative variable.
      filters = variablesFilter.getVariableInfo(variableOp.getSymName(),
                                                variableType.getRank());
    }

    if (variableType.isScalar()) {
      // Scalar variable.
      bool isVisible = llvm::any_of(
          filters, [](const marco::VariableFilter::Filter &filter) {
            return filter.isVisible();
          });

      printableIndicesList.emplace_back(isVisible);
    } else {
      // Array variable.
      IndexSet printableIndices = getPrintableIndices(variableType, filters);
      printableIndicesList.emplace_back(printableIndices);
    }
  }

  builder.create<mlir::runtime::PrintableIndicesOp>(modelOp.getLoc(),
                                                    printableIndicesList);

  return mlir::success();
}

mlir::LogicalResult BaseModelicaToRuntimeConversionPass::createDerivativesMapOp(
    mlir::OpBuilder &builder, mlir::ModuleOp moduleOp, ModelOp modelOp,
    llvm::ArrayRef<VariableOp> variables) {
  mlir::OpBuilder::InsertionGuard guard(builder);
  builder.setInsertionPointToEnd(moduleOp.getBody());

  // Map the position of the variables for faster lookups.
  llvm::DenseMap<mlir::SymbolRefAttr, size_t> positionsMap;

  for (size_t i = 0, e = variables.size(); i < e; ++i) {
    VariableOp variableOp = variables[i];
    auto name = mlir::FlatSymbolRefAttr::get(variableOp.getSymNameAttr());
    positionsMap[name] = i;
  }

  // Compute the positions of the derivatives.
  llvm::SmallVector<int64_t> derivatives;

  const DerivativesMap &derivativesMap = modelOp.getProperties().derivativesMap;

  for (VariableOp variable : variables) {
    if (isReservedVariable(variable.getSymName())) {
      continue;
    }

    if (auto derivative = derivativesMap.getDerivative(
            mlir::FlatSymbolRefAttr::get(variable.getSymNameAttr()))) {
      auto it = positionsMap.find(*derivative);

      if (it == positionsMap.end()) {
        return mlir::failure();
      }

      derivatives.push_back(static_cast<int64_t>(it->getSecond()));
    } else {
      derivatives.push_back(-1);
    }
  }

  builder.create<mlir::runtime::DerivativesMapOp>(
      modelOp.getLoc(), builder.getI64ArrayAttr(derivatives));

  return mlir::success();
}

mlir::LogicalResult BaseModelicaToRuntimeConversionPass::createVariableGetters(
    mlir::OpBuilder &builder, mlir::ModuleOp moduleOp, ModelOp modelOp,
    llvm::ArrayRef<VariableOp> variables) {
  mlir::OpBuilder::InsertionGuard guard(builder);

  // Create a getter for each variable.
  size_t variableGetterCounter = 0;
  llvm::SmallVector<mlir::Attribute> getterNames;

  for (VariableOp variable : variables) {
    if (isReservedVariable(variable.getSymName())) {
      continue;
    }

    builder.setInsertionPointToEnd(moduleOp.getBody());
    VariableType variableType = variable.getType();

    auto getterOp = builder.create<mlir::runtime::VariableGetterOp>(
        variable.getLoc(),
        "var_getter_" + std::to_string(variableGetterCounter++),
        variableType.getRank());

    getterNames.push_back(
        mlir::FlatSymbolRefAttr::get(getterOp.getSymNameAttr()));

    mlir::Block *bodyBlock = getterOp.addEntryBlock();
    builder.setInsertionPointToStart(bodyBlock);

    mlir::Value getOp =
        builder.create<QualifiedVariableGetOp>(variable.getLoc(), variable);

    mlir::Value result = getOp;

    if (mlir::isa<mlir::TensorType>(result.getType())) {
      result = builder.create<TensorExtractOp>(result.getLoc(), result,
                                               getterOp.getIndices());
    }

    result = builder.create<CastOp>(result.getLoc(),
                                    getterOp.getResultTypes()[0], result);

    builder.create<mlir::runtime::ReturnOp>(result.getLoc(), result);
  }

  // Create the operation collecting all the getters.
  builder.setInsertionPointToEnd(moduleOp.getBody());

  builder.create<mlir::runtime::VariableGettersOp>(
      modelOp.getLoc(), builder.getArrayAttr(getterNames));

  return mlir::success();
}

mlir::LogicalResult BaseModelicaToRuntimeConversionPass::createInitFunction(
    mlir::RewriterBase &rewriter,
    mlir::SymbolTableCollection &symbolTableCollection, mlir::ModuleOp moduleOp,
    ModelOp modelOp, llvm::ArrayRef<VariableOp> variables) {
  mlir::OpBuilder::InsertionGuard guard(rewriter);
  rewriter.setInsertionPointToEnd(moduleOp.getBody());

  auto initFunctionOp =
      rewriter.create<mlir::runtime::InitFunctionOp>(modelOp.getLoc());

  mlir::Block *entryBlock =
      rewriter.createBlock(&initFunctionOp.getBodyRegion());

  rewriter.setInsertionPointToStart(entryBlock);

  // Initialize the variables to zero.
  for (VariableOp variable : variables) {
    VariableType variableType = variable.getType();

    auto constantMaterializableElementType =
        mlir::dyn_cast<ConstantMaterializableTypeInterface>(
            variableType.getElementType());

    if (!constantMaterializableElementType) {
      return mlir::failure();
    }

    mlir::Value zeroValue =
        constantMaterializableElementType.materializeIntConstant(
            rewriter, variable.getLoc(), 0);

    if (!variableType.isScalar()) {
      zeroValue = rewriter.create<TensorBroadcastOp>(
          zeroValue.getLoc(), variable.getType().toTensorType(), zeroValue);
    }

    rewriter.create<QualifiedVariableSetOp>(variable.getLoc(), variable,
                                            zeroValue);
  }

  rewriter.setInsertionPointToEnd(&initFunctionOp.getBodyRegion().back());
  rewriter.create<mlir::runtime::YieldOp>(modelOp.getLoc());

  llvm::SmallVector<VariableGetOp> variableGetOps;

  initFunctionOp->walk(
      [&](VariableGetOp getOp) { variableGetOps.push_back(getOp); });

  for (VariableGetOp getOp : variableGetOps) {
    auto variableOp = symbolTableCollection.lookupSymbolIn<VariableOp>(
        modelOp, getOp.getVariableAttr());

    rewriter.setInsertionPoint(getOp);
    rewriter.replaceOpWithNewOp<QualifiedVariableGetOp>(getOp, variableOp);
  }

  return mlir::success();
}

mlir::LogicalResult BaseModelicaToRuntimeConversionPass::createDeinitFunction(
    mlir::OpBuilder &builder, mlir::ModuleOp moduleOp, ModelOp modelOp) {
  mlir::OpBuilder::InsertionGuard guard(builder);
  builder.setInsertionPointToEnd(moduleOp.getBody());

  auto deinitFunctionOp =
      builder.create<mlir::runtime::DeinitFunctionOp>(modelOp.getLoc());

  mlir::Block *entryBlock =
      builder.createBlock(&deinitFunctionOp.getBodyRegion());

  builder.setInsertionPointToStart(entryBlock);
  builder.create<mlir::runtime::YieldOp>(modelOp.getLoc());

  return mlir::success();
}

mlir::LogicalResult BaseModelicaToRuntimeConversionPass::declareGlobalVariables(
    mlir::OpBuilder &builder,
    mlir::SymbolTableCollection &symbolTableCollection, mlir::ModuleOp moduleOp,
    llvm::ArrayRef<VariableOp> variables,
    llvm::StringMap<GlobalVariableOp> &globalVariablesMap) {
  mlir::OpBuilder::InsertionGuard guard(builder);
  builder.setInsertionPointToStart(moduleOp.getBody());

  for (VariableOp variable : variables) {
    auto globalVariableOp = builder.create<GlobalVariableOp>(
        variable.getLoc(), "var", variable.getType().toArrayType());

    symbolTableCollection.getSymbolTable(moduleOp).insert(
        globalVariableOp, moduleOp.getBody()->begin());

    globalVariableOp->setAttr("fmi3_var_name", builder.getStringAttr(variable.getSymName()));
    globalVariablesMap[variable.getSymName()] = globalVariableOp;
  }

  return mlir::success();
}

mlir::LogicalResult
BaseModelicaToRuntimeConversionPass::convertQualifiedVariableAccesses(
    mlir::SymbolTableCollection &symbolTables, mlir::ModuleOp moduleOp,
    ModelOp modelOp, llvm::StringMap<GlobalVariableOp> &globalVariablesMap) {
  mlir::IRRewriter rewriter(modelOp);

  auto getGlobalVariableFn = [&](VariableOp variableOp) -> GlobalVariableOp {
    assert(globalVariablesMap.contains(variableOp.getSymName()));
    return globalVariablesMap[variableOp.getSymName()];
  };

  llvm::SmallVector<QualifiedVariableGetOp> getOps;
  llvm::SmallVector<QualifiedVariableSetOp> setOps;

  moduleOp.walk([&](mlir::Operation *op) {
    if (auto getOp = mlir::dyn_cast<QualifiedVariableGetOp>(op)) {
      VariableOp variableOp = getOp.getVariableOp(symbolTables);
      auto parentModelOp = variableOp->getParentOfType<ModelOp>();

      if (parentModelOp && parentModelOp == modelOp) {
        getOps.push_back(getOp);
      }

      return;
    }

    if (auto setOp = mlir::dyn_cast<QualifiedVariableSetOp>(op)) {
      VariableOp variableOp = setOp.getVariableOp(symbolTables);
      auto parentModelOp = variableOp->getParentOfType<ModelOp>();

      if (parentModelOp && parentModelOp == modelOp) {
        setOps.push_back(setOp);
      }
    }
  });

  for (QualifiedVariableGetOp getOp : getOps) {
    rewriter.setInsertionPoint(getOp);
    VariableOp variableOp = getOp.getVariableOp(symbolTables);

    mlir::Value replacement = rewriter.create<GlobalVariableGetOp>(
        getOp.getLoc(), getGlobalVariableFn(variableOp));

    auto arrayType = mlir::cast<ArrayType>(replacement.getType());

    if (arrayType.isScalar()) {
      replacement = rewriter.create<LoadOp>(replacement.getLoc(), replacement);
    } else if (mlir::isa<mlir::TensorType>(getOp.getResult().getType())) {
      replacement = rewriter.create<ArrayToTensorOp>(
          replacement.getLoc(), variableOp.getType().toTensorType(),
          replacement);
    }

    rewriter.replaceOp(getOp, replacement);
  }

  for (QualifiedVariableSetOp setOp : setOps) {
    rewriter.setInsertionPoint(setOp);
    VariableOp variableOp = setOp.getVariableOp(symbolTables);

    mlir::Value globalVariable = rewriter.create<GlobalVariableGetOp>(
        setOp.getLoc(), getGlobalVariableFn(variableOp));

    mlir::Value writtenValue = setOp.getValue();
    auto variableArrayType = mlir::cast<ArrayType>(globalVariable.getType());

    if (variableArrayType.isScalar()) {
      if (mlir::Type expectedType = variableArrayType.getElementType();
          writtenValue.getType() != expectedType) {
        writtenValue = rewriter.create<CastOp>(writtenValue.getLoc(),
                                               expectedType, writtenValue);
      }

      rewriter.create<StoreOp>(setOp.getLoc(), writtenValue, globalVariable);
    } else {
      if (mlir::isa<mlir::TensorType>(writtenValue.getType())) {
        writtenValue = rewriter.create<TensorToArrayOp>(
            writtenValue.getLoc(), globalVariable.getType(), writtenValue);
      }

      mlir::Value destination = globalVariable;
      auto indices = setOp.getIndices();

      if (!indices.empty()) {
        destination = rewriter.create<SubscriptionOp>(setOp.getLoc(),
                                                      destination, indices);
      }

      auto destinationShapedType =
          mlir::cast<mlir::ShapedType>(destination.getType());

      if (destinationShapedType.getShape().empty()) {
        rewriter.create<StoreOp>(setOp.getLoc(), writtenValue, destination);
      } else {
        rewriter.create<ArrayCopyOp>(setOp.getLoc(), writtenValue, destination);
      }
    }

    rewriter.eraseOp(setOp);
  }

  return mlir::success();
}

GlobalVariableOp BaseModelicaToRuntimeConversionPass::declareTimeVariable(
    mlir::OpBuilder &builder, mlir::ModuleOp moduleOp,
    mlir::SymbolTableCollection &symbolTableCollection) {
  mlir::OpBuilder::InsertionGuard guard(builder);
  builder.setInsertionPointToStart(moduleOp.getBody());

  auto timeType = RealType::get(builder.getContext());

  auto globalVariableOp = builder.create<GlobalVariableOp>(
      moduleOp.getLoc(), "time", ArrayType::get({}, timeType));

  symbolTableCollection.getSymbolTable(moduleOp).insert(globalVariableOp);
  return globalVariableOp;
}

mlir::LogicalResult BaseModelicaToRuntimeConversionPass::createTimeGetterOp(
    mlir::OpBuilder &builder, mlir::ModuleOp moduleOp,
    mlir::SymbolTableCollection &symbolTableCollection,
    GlobalVariableOp timeVariableOp) {
  mlir::OpBuilder::InsertionGuard guard(builder);
  builder.setInsertionPointToEnd(moduleOp.getBody());

  mlir::Location loc = timeVariableOp.getLoc();

  auto functionOp = builder.create<mlir::runtime::FunctionOp>(
      loc, "getTime", builder.getFunctionType({}, builder.getF64Type()));

  symbolTableCollection.getSymbolTable(moduleOp).insert(functionOp);

  mlir::Block *entryBlock = functionOp.addEntryBlock();
  builder.setInsertionPointToStart(entryBlock);

  mlir::Value array = builder.create<GlobalVariableGetOp>(loc, timeVariableOp);

  mlir::Value result = builder.create<LoadOp>(loc, array);

  result = builder.create<CastOp>(loc, builder.getF64Type(), result);
  builder.create<mlir::runtime::ReturnOp>(loc, result);

  return mlir::success();
}

mlir::LogicalResult BaseModelicaToRuntimeConversionPass::createTimeSetterOp(
    mlir::OpBuilder &builder, mlir::ModuleOp moduleOp,
    mlir::SymbolTableCollection &symbolTableCollection,
    GlobalVariableOp timeVariableOp) {
  mlir::OpBuilder::InsertionGuard guard(builder);
  builder.setInsertionPointToEnd(moduleOp.getBody());

  mlir::Location loc = timeVariableOp.getLoc();

  auto functionOp = builder.create<mlir::runtime::FunctionOp>(
      loc, "setTime", builder.getFunctionType(builder.getF64Type(), {}));

  symbolTableCollection.getSymbolTable(moduleOp).insert(functionOp);

  mlir::Block *entryBlock = functionOp.addEntryBlock();
  builder.setInsertionPointToStart(entryBlock);

  mlir::Value array = builder.create<GlobalVariableGetOp>(loc, timeVariableOp);

  mlir::Value newTime = builder.create<CastOp>(
      loc, RealType::get(builder.getContext()), functionOp.getArgument(0));

  builder.create<StoreOp>(loc, newTime, array);
  builder.create<mlir::runtime::ReturnOp>(loc);

  return mlir::success();
}

mlir::LogicalResult
BaseModelicaToRuntimeConversionPass::convertTimeOp(mlir::ModuleOp moduleOp) {
  mlir::IRRewriter rewriter(moduleOp);

  moduleOp.walk([&](TimeOp timeOp) {
    rewriter.setInsertionPoint(timeOp);
    auto timeType = timeOp.getType();

    auto globalGetOp = rewriter.create<GlobalVariableGetOp>(
        timeOp.getLoc(), ArrayType::get({}, timeType), "time");

    rewriter.replaceOpWithNewOp<LoadOp>(timeOp, globalGetOp);
  });

  return mlir::success();
}

namespace mlir {
std::unique_ptr<mlir::Pass> createBaseModelicaToRuntimeConversionPass() {
  return std::make_unique<BaseModelicaToRuntimeConversionPass>();
}

std::unique_ptr<mlir::Pass> createBaseModelicaToRuntimeConversionPass(
    const BaseModelicaToRuntimeConversionPassOptions &options) {
  return std::make_unique<BaseModelicaToRuntimeConversionPass>(options);
}
} // namespace mlir
