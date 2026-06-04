#define DEBUG_TYPE "insert-fmi3-info"

#include "marco/Dialect/BaseModelica/Transforms/InsertFMI3Info.h"
#include "marco/Dialect/BaseModelica/IR/Dialect.h"
#include "marco/Dialect/FMI3/IR/Dialect.h"
#include "llvm/Support/Debug.h"
#include "llvm/Support/Chrono.h"
#include "llvm/Support/FormatVariadic.h"
#include "llvm/ADT/TypeSwitch.h"
#include "llvm/ADT/SetVector.h"

#include <random>


namespace mlir::bmodelica {
#define GEN_PASS_DEF_INSERTFMI3INFOPASS
#include "marco/Dialect/BaseModelica/Transforms/Passes.h.inc"
} // namespace mlir::bmodelica

using namespace ::mlir::bmodelica;

namespace {
  struct FMUInfo {
  llvm::StringMap<llvm::SmallVector<std::string>> initialDependencies;
  llvm::StringMap<llvm::SmallVector<std::string>> dynamicDependencies;
};
}

namespace {
class InsertFMI3InfoPass 
: public mlir::bmodelica::impl::InsertFMI3InfoPassBase<InsertFMI3InfoPass> {

  FMUInfo info;
public:
  using InsertFMI3InfoPassBase::InsertFMI3InfoPassBase;

  void runOnOperation() override;
  mlir::LogicalResult processModelOp(ModelOp modelOp);

private:
  std::string generateInstanceToken(llvm::StringRef modelName);
  void createVariableOp(mlir::OpBuilder &builder, mlir::ModuleOp moduleOp, VariableOp var, int index, StartOp start, bool isState);
  mlir::Type getType(mlir::OpBuilder &builder, VariableOp var);
  mlir::fmi3::Causality getCausality(VariableOp var);
  mlir::fmi3::Variability getVariability(VariableOp var);
  llvm::SmallVector<int64_t> getDimensions(VariableOp var);
  mlir::Attribute getStartValuesType(mlir::OpBuilder &builder, const mlir::TypedAttr &valueAttr);
};
} // namespace


void InsertFMI3InfoPass::runOnOperation() {
  llvm::SmallVector<ModelOp,1> modelOps;
  walkClasses(getOperation(), [&](mlir::Operation *op) {
    if (auto modelOp = mlir::dyn_cast<ModelOp>(op)) {
      modelOps.push_back(modelOp);
    }
  });

  if (mlir::failed(mlir::failableParallelForEach(
          &getContext(), modelOps,
          [&](ModelOp modelOp) { return processModelOp(modelOp); }))) {
    return signalPassFailure();
  }
}

mlir::LogicalResult InsertFMI3InfoPass::processModelOp(ModelOp modelOp) {
  
  auto moduleOp = modelOp->getParentOfType<mlir::ModuleOp>();
  mlir::OpBuilder builder(moduleOp);
  

  // Model Name
  builder.setInsertionPointToEnd(moduleOp.getBody());
  builder.create<mlir::fmi3::ModelNameOp>(modelOp.getLoc(), modelOp.getSymName());
  
  // Model Instance Token
  builder.setInsertionPointToEnd(moduleOp.getBody());
  builder.create<mlir::fmi3::InstanceTokenOp>(modelOp.getLoc(), generateInstanceToken(modelOp.getSymName()));
  
  // Model Experiment Start End Time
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
  builder.create<mlir::fmi3::StartTimeOp>(moduleOp->getLoc(),
                                             startTime ? *startTime : nullptr);

  builder.setInsertionPointToEnd(moduleOp.getBody());
  builder.create<mlir::fmi3::EndTimeOp>(moduleOp->getLoc(),
                                           endTime ? *endTime : nullptr);

                                    
  // Model Variables and Start values
  llvm::SmallVector<int32_t> outputs;
  llvm::StringMap<int32_t> variables;
  
  // Model States
  llvm::SmallVector<std::pair<llvm::StringRef, llvm::StringRef>> states;
  for(auto der : modelOp.getDerivativesMap().getDerivedVariables()){
    states.push_back({der.getRootReference(), modelOp.getDerivativesMap().getDerivative(der).value().getRootReference()});
  }

  builder.setInsertionPointToEnd(moduleOp.getBody());
  llvm::SmallVector<int64_t> dim;
  std::string name = "time";
  variables[name] = 0;
  builder.create<mlir::fmi3::VariableOp>(modelOp.getLoc(), 
  name, builder.getF64Type(), builder.getI64ArrayAttr(dim), 0, mlir::fmi3::Causality::Independent, mlir::fmi3::Variability::Continuous);
  
  // startOp collection
  llvm::SmallVector<int32_t> unknowns;
  llvm::StringMap<StartOp> starts;
  modelOp.walk([&](StartOp startOp) {
    if(!startOp.getEach()){ // each already solved
      if(!startOp.getImplicit()){
        starts[startOp.getVariable().getRootReference()] = startOp;
      }
    }
  });

  int i = 1;
  for(auto variable : modelOp.getVariables()){

    bool isState = false;
    variables[variable.getSymName()] = i;
    if(getCausality(variable)==mlir::fmi3::Causality::Output){
      outputs.push_back(i);
    }else if(getCausality(variable)==mlir::fmi3::Causality::Local){
      for(auto state : states){
        if(variable.getSymName()==state.first || variable.getSymName()==state.second){
          isState=true;
          break;
        }
      }
    }
    auto start = starts.lookup(variable.getSymName());
    // store the values without start value
    if(!start){
      unknowns.push_back(i);
    }
    createVariableOp(builder, moduleOp, variable, i++, start, isState);      
  }

  // Model State Variables and Derivatives
  for(auto der : states){
    builder.setInsertionPointToEnd(moduleOp.getBody());
    builder.create<mlir::fmi3::DerivativeOp>(modelOp.getLoc(), variables.lookup(der.second), variables.lookup(der.first));
  }

  // Model Outputs Variables
  if(!outputs.empty()){
    builder.setInsertionPointToEnd(moduleOp.getBody());
    builder.create<mlir::fmi3::OutputListOp>(modelOp.getLoc(), builder.getI32ArrayAttr(outputs)); 
  }

  // Model Unknowns Variables
  if(!unknowns.empty()){
    builder.setInsertionPointToEnd(moduleOp.getBody());
    builder.create<mlir::fmi3::InitialUnknownOp>(modelOp.getLoc(), builder.getI32ArrayAttr(unknowns)); 
  }
  

 

  return mlir::success();
}


std::string InsertFMI3InfoPass:: generateInstanceToken(llvm::StringRef modelName){
    
    std::mt19937 localGen(llvm::hash_value(modelName));
    llvm::SmallString<36> token;
    std::uniform_int_distribution<> hexDist(0, 15);
    for(int i = 0; i<36; i++){
      if(i == 8 || i == 13 || i == 18 || i == 23){
        token.push_back('-');
      }else{
        int offset = hexDist(localGen);
        token.push_back(offset<10? ('0'+offset) : ('a'+offset-10));
      }
    }
    std::string result = ("{"+token+"}").str();
    
    return result;
  }

void InsertFMI3InfoPass:: createVariableOp(mlir::OpBuilder &builder, mlir::ModuleOp moduleOp, VariableOp var, int index, StartOp start, bool isState){
  builder.setInsertionPointToEnd(moduleOp.getBody());
  auto varOp = builder.create<mlir::fmi3::VariableOp>(var.getLoc(),
    var.getSymName(), getType(builder, var), builder.getI64ArrayAttr(getDimensions(var)),
    index, getCausality(var), getVariability(var)
  );
  // startOp
  if(start){
    mlir::Block &block = start.getBodyRegion().front();
    // check first Operand of the last YieldOp (if ConstantOp OK)
    auto op = mlir::dyn_cast<YieldOp>(block.getTerminator());
    // add start attr only if constant type
    if(auto c = op.getOperand(0).getDefiningOp<ConstantOp>()){ 
      if((getCausality(var)==mlir::fmi3::Causality::Local || var.isOutput()) && start.getFixed()){ // local or output with start value -> initial=exact
          varOp.setIsExactInitial(true);
        }
        builder.setInsertionPointToEnd(moduleOp.getBody());
        builder.create<mlir::fmi3::StartOp>(var.getLoc(),
          index, getType(builder, var), 
          getStartValuesType(builder, c.getValue()));
      }else if(var.isParameter()){
        // change parameter to calculatedParameter (if no ConstantOp)
        varOp.setCausality(mlir::fmi3::Causality::CalculatedParameter);
      }
  }else{ // check if is algebraic
    if(getCausality(var)==mlir::fmi3::Causality::Local && !isState){
      varOp.setIsAlgebraic(true);
    }
  }
}  

mlir::Type InsertFMI3InfoPass::getType(mlir::OpBuilder &builder, VariableOp var){
  return llvm::TypeSwitch<mlir::Type, mlir::Type>(
      var.getType().getElementType()
    ).Case<RealType>([&](auto t){return builder.getF64Type();})
    .Case<IntegerType>([&](auto t){return builder.getI32Type();})
    .Case<BooleanType>([&](auto t){return builder.getI1Type();})
    .Default([&](auto t){ 
      var.getType().getElementType().dump(); 
      return builder.getF64Type();});
}

mlir::fmi3::Causality InsertFMI3InfoPass::getCausality(VariableOp var){
  if(var.isParameter()){
      return mlir::fmi3::Causality::Parameter;
    }
    if(var.isInput()){
      return mlir::fmi3::Causality::Input;
    }
    if(var.isOutput()){
      return mlir::fmi3::Causality::Output;
    }
    return mlir::fmi3::Causality::Local;  // local state
}

mlir::fmi3::Variability InsertFMI3InfoPass::getVariability(VariableOp var){
  if(var.isConstant()){
      return mlir::fmi3::Variability::Constant;
    }else if(var.isDiscrete()){
      return mlir::fmi3::Variability::Discrete;
    }else{
      if(var.isParameter()){
        return mlir::fmi3::Variability::Fixed;
      }
      return mlir::fmi3::Variability::Continuous; // continuous
    }
}

llvm::SmallVector<int64_t> InsertFMI3InfoPass::getDimensions(VariableOp var){
  llvm::SmallVector<int64_t> dimensions;
  for(auto v : var.getType().getShape()){
    dimensions.push_back(v);
  }
  return dimensions;
}

mlir::Attribute InsertFMI3InfoPass::getStartValuesType(mlir::OpBuilder &builder, const mlir::TypedAttr &valueAttr){
  return llvm::TypeSwitch<mlir::Type, mlir::Attribute>(valueAttr.getType())
    .Case<RealType>([&](auto t) {
      auto value = mlir::dyn_cast<RealAttr>(valueAttr).getValue();
      return builder.getFloatAttr(builder.getF64Type(), value);
    })
    .Case<IntegerType>([&](auto t) {
      auto value = mlir::dyn_cast<IntegerAttr>(valueAttr).getValue();
      return builder.getIntegerAttr(builder.getI32Type(), value.sextOrTrunc(32));
    })
    .Case<BooleanType>([&](auto t) {
      auto value = mlir::dyn_cast<BooleanAttr>(valueAttr).getValue();
      return builder.getBoolAttr(value);
    })
    .Case<mlir::TensorType>([&](auto t) -> mlir::Attribute {
      auto shape = mlir::dyn_cast<mlir::TensorType>(valueAttr.getType()).getShape();
      if(auto valuesAttr = mlir::dyn_cast<DenseRealElementsAttr>(valueAttr)){
        auto tensorType = mlir::RankedTensorType::get(shape,
                                                  builder.getF64Type());
        return mlir::DenseElementsAttr::get(
          mlir::cast<mlir::ShapedType>(tensorType),
          valuesAttr.getValues());
      }
      if(auto valuesAttr = mlir::dyn_cast<DenseIntegerElementsAttr>(valueAttr)){
        auto tensorType = mlir::RankedTensorType::get(shape,
                                                  builder.getI32Type());
        return mlir::DenseElementsAttr::get(
          mlir::cast<mlir::ShapedType>(tensorType),
          valuesAttr.getValues());
      }
      if(auto valuesAttr = mlir::dyn_cast<DenseBooleanElementsAttr>(valueAttr)){
        return builder.getBoolArrayAttr(valuesAttr.getValues());
      }
      return nullptr;
    })
    .Default([&](auto t) {
      return nullptr;
    });
}


namespace mlir::bmodelica {

std::unique_ptr<mlir::Pass> createInsertFMI3InfoPass() {
  return std::make_unique<InsertFMI3InfoPass>();
}  
} // namespace mlir::bmodelica