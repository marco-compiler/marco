#define DEBUG_TYPE "insert-fmi3-info"

#include "marco/Dialect/BaseModelica/Transforms/InsertFMI3Info.h"
#include "marco/Dialect/BaseModelica/IR/Dialect.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "marco/Dialect/FMI3/IR/Dialect.h"
#include "llvm/Support/Debug.h"
#include "llvm/Support/Chrono.h"
#include "llvm/Support/FormatVariadic.h"
#include "llvm/ADT/TypeSwitch.h"
#include "llvm/ADT/SetVector.h"

#include "marco/Dialect/BaseModelica/Transforms/Modeling/Bridge.h"
#include "marco/Modeling/ArrayVariablesDependencyGraph.h"
#include "marco/Modeling/DependencyGraph.h"

#include <random>


namespace mlir::bmodelica {
#define GEN_PASS_DEF_INSERTFMI3INFOPASS
#include "marco/Dialect/BaseModelica/Transforms/Passes.h.inc"
} // namespace mlir::bmodelica

using namespace ::mlir::bmodelica;
using namespace ::mlir::bmodelica::bridge;

namespace {
  
  struct DepVar {
    llvm::StringRef varName;
    IndexSet indices;
  };

  class DependencyMap {
    private:
    llvm::StringMap<IndexSet> depMap;
    public:
    void insertDepVar(llvm::StringRef var, IndexSet indices){
      depMap[var] += indices;
    }
    void insertDepVars(llvm::SmallVector<DepVar> dependents){
      for(auto dep : dependents){
        insertDepVar(dep.varName, dep.indices);
      }
    }
    IndexSet lookupDepVarIndices(llvm::StringRef var){
      return depMap.lookup(var);
    }
    llvm::SmallVector<llvm::StringRef> allDepVars(){
      return llvm::SmallVector<llvm::StringRef>(depMap.keys().begin(), depMap.keys().end());
    }
    bool hasDepVar(llvm::StringRef var){
      return depMap.count(var)>0;
    }
    llvm::SmallVector<DepVar> lookupDepVars(llvm::StringRef var, bool removeSelfDep){
      llvm::SmallVector<DepVar, 1> depVars;
      for(auto &[k, v] : depMap){
        if(removeSelfDep && var==k){
          continue;
        }
        depVars.push_back(DepVar{k, v});
      }
      return depVars;
    }
  };

  class DependentDepsMap {
    llvm::StringMap<llvm::DenseMap<IndexSet, DependencyMap>> DependentDeps;

    public:
    void addDep(DepVar dependentVar, DepVar dependencyVar) {
      // if(dependencyVar.indices.size() > 1){
      //   for(auto index : dependencyVar.indices){
      //     DependentDeps[dependentVar.varName][IndexSet(index)].insertDepVar(dependencyVar.varName, dependencyVar.indices);
      //   }
      // }else
      {
        DependentDeps[dependentVar.varName][dependentVar.indices].insertDepVar(dependencyVar.varName, dependencyVar.indices);
      }
      
    }
    DependencyMap lookupDeps(DepVar dependentVar) {
      DependencyMap dependencyMap;
      for(auto &[indices, depMap] : DependentDeps.lookup(dependentVar.varName)){
        if(!indices.intersect(dependentVar.indices).empty()){
          dependencyMap.insertDepVars(depMap.lookupDepVars(dependentVar.varName, false));
        }
      }
      return dependencyMap;
    }

    llvm::StringMap<llvm::DenseMap<IndexSet, DependencyMap>> &getMap() {
      return DependentDeps;
    }
    void findAllDependencies() {
      llvm::StringMap<IndexSet> closure;
      for(auto &[k, v] : DependentDeps){
        for(auto &[varIndices, depMap]: v){
          llvm::SmallVector<DepVar> queue;
          for(auto varName : depMap.allDepVars()){
            for(auto index : depMap.lookupDepVarIndices(varName)){
              queue.push_back(DepVar{varName, IndexSet(index)});
            }
          }
          while(!queue.empty()){
            DepVar current = queue.back();

            queue.pop_back();
            for(auto currentIndex : current.indices){
              auto currentDepMap = lookupDeps(DepVar{current.varName, IndexSet(currentIndex)});
              for(auto subDep : currentDepMap.allDepVars()){
                auto subDepIndices = currentDepMap.lookupDepVarIndices(subDep);
                // check if contains the subdep
                if(!depMap.hasDepVar(subDep) || !depMap.lookupDepVarIndices(subDep).contains(subDepIndices)){
                  depMap.insertDepVar(subDep, IndexSet(subDepIndices));
                  // check if the current node was already totally visited -> no more visit of its subDeps
                  if(!closure.contains(current.varName) || !closure.lookup(current.varName).contains(currentIndex)){
                    queue.push_back(DepVar{subDep, IndexSet(subDepIndices)});
                  }
                }
              }
            }
          }
          
          // add the interested var
          closure[k] += varIndices;
        }
        
      }
        
    }

    llvm::StringMap<DependencyMap> mergedIndicesMap() {
      llvm::StringMap<DependencyMap> mergedMap;

      for(auto &[k, v] : DependentDeps){
        for(auto &[varIndices, depMap]: v){
          // not add the dep if self-dep
          mergedMap[k].insertDepVars(depMap.lookupDepVars(k, true));
        }
      }

      llvm::errs() << "PRINT DEPS AFTER MERGE INDICES\n";
      for(auto &[k, v] : mergedMap){
        llvm::errs() << "VAR " << k << " has dependents: \n";
        for(auto dep : v.allDepVars()){
          auto depedentIndices = v.lookupDepVarIndices(dep);
          llvm:: errs() << "  " << dep << " " << depedentIndices << "\n";
        }
      }
      return mergedMap;
    }
    
  };

  }

namespace {
class InsertFMI3InfoPass 
: public mlir::bmodelica::impl::InsertFMI3InfoPassBase<InsertFMI3InfoPass> {
  mlir::Type realType, integerType;

public:
  using InsertFMI3InfoPassBase::InsertFMI3InfoPassBase;

  void runOnOperation() override;
  mlir::LogicalResult processModelOp(ModelOp modelOp);

private:
  static std::string getTime();
  std::string generateInstantiationToken(llvm::StringRef modelName);
  mlir::fmi3::VariableOp createVariableOp(mlir::OpBuilder &builder, mlir::ModuleOp moduleOp, VariableOp var, int index, StartOp start, bool isState, llvm::SmallVector<int32_t> &unknowns);
  // void createVariableSetterOp(mlir::OpBuilder &builder, mlir::Location loc, VariableOp varOp, mlir::fmi3::VariableOp var);
  // void createVariableGetterOp(mlir::OpBuilder &builder, mlir::Location loc, VariableOp varOp, mlir::fmi3::VariableOp var);
  // void createVariableGetOp(mlir::OpBuilder &builder, mlir::Location loc, VariableOp varOp, mlir::fmi3::VariableOp var);
  mlir::Type getType(mlir::OpBuilder &builder, VariableOp var);
  mlir::fmi3::Causality getCausality(VariableOp var);
  mlir::fmi3::Variability getVariability(VariableOp var);
  llvm::SmallVector<int64_t> getDimensions(VariableOp var);
  mlir::Attribute getStartValuesAttr(mlir::OpBuilder &builder, const mlir::TypedAttr &valueAttr);
  llvm::SmallVector<int32_t> getInitialDependencies(int32_t var, const llvm::DenseMap<int32_t, llvm::SmallSetVector<int32_t,1>> &initialDependencies, const llvm::DenseMap<int32_t, mlir::fmi3::VariableOp> &varOps, llvm::SmallSetVector<int32_t, 1> *workingDep);
  llvm::SmallVector<int32_t> getDynamicDependencies(int32_t var, const llvm::DenseMap<int32_t, llvm::SmallSetVector<int32_t,1>> &dynamicDependencies, const llvm::DenseMap<int32_t, mlir::fmi3::VariableOp> &varOps, llvm::SmallSetVector<int32_t, 1> *workingDep);
  mlir::LogicalResult createDependentDepMap(ModelOp modelOp, llvm::SmallVector<EquationInstanceOp> &initialEqs, DependentDepsMap &initialDependentDeps);

  std::optional<std::reference_wrapper<VariableAccessAnalysis>>getVariableAccessAnalysis(EquationTemplateOp equationTemplate, mlir::SymbolTableCollection &symbolTableCollection);
};
} // namespace


void InsertFMI3InfoPass::runOnOperation() {
  llvm::SmallVector<ModelOp,1> modelOps;
  walkClasses(getOperation(), [&](mlir::Operation *op) {
    if (auto modelOp = mlir::dyn_cast<ModelOp>(op)) {
      modelOps.push_back(modelOp);
    }
  });
  
  // TODO: Real and Integer types have bitwidth depending on CodeGenOptions.bitwidth. 
  // Now the two types are sharing the same value of bit-width(default=64). According to FMI3 standards: 
  // Float can be of 32, 64 bit
  // Integer can be 8, 16, 32, 64 bit  
  
  // define realType and IntegerType
  mlir::DataLayout dataLayout(getOperation());
  int integerBitWidth = dataLayout.getTypeSizeInBits(IntegerType::get(&getContext()));
  int realBitWidth = dataLayout.getTypeSizeInBits(RealType::get(&getContext()));
  
  if(realBitWidth <= 16){
    realType = mlir::Float16Type::get(&getContext());
  }else if(realBitWidth <= 32) {
    realType = mlir::Float32Type::get(&getContext());
  }else if(realBitWidth <= 64) {
    realType = mlir::Float64Type::get(&getContext());
  }else{
    realType = mlir::Float128Type::get(&getContext());
  }
  integerType = mlir::IntegerType::get(&getContext(), integerBitWidth);

  // Create bitwidth Operations
  auto moduleOp = getOperation();
  mlir::OpBuilder builder(getOperation());
  builder.setInsertionPointToEnd(moduleOp.getBody());
  builder.create<mlir::fmi3::RealBitWidthOp>(moduleOp.getLoc(), realBitWidth);
  builder.setInsertionPointToEnd(moduleOp.getBody());
  builder.create<mlir::fmi3::IntegerBitWidthOp>(moduleOp.getLoc(), integerBitWidth);

  /*
  if (mlir::failed(mlir::failableParallelForEach(
          &getContext(), modelOps,
          [&](ModelOp modelOp) { return processModelOp(modelOp); }))) {
    return signalPassFailure();
  }
  */
  for (ModelOp modelOp : modelOps) {
    if (mlir::failed(processModelOp(modelOp))) {
      return signalPassFailure();
    }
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
  builder.create<mlir::fmi3::InstantiationTokenOp>(modelOp.getLoc(), generateInstantiationToken(modelOp.getSymName()));
  
  // Model Description
  builder.setInsertionPointToEnd(moduleOp.getBody());
  builder.create<mlir::fmi3::ModelDescOp>(modelOp.getLoc(), getTime());
  // Model Description
  builder.setInsertionPointToEnd(moduleOp.getBody());
  builder.create<mlir::fmi3::CosimulationOp>(modelOp.getLoc(), modelOp.getSymName());

  
  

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

                                    
  // Model Variables and Start value

  llvm::SmallVector<int32_t> outputs;
  llvm::SmallVector<int32_t> dynamics;
  llvm::StringMap<int32_t> variables;
  llvm::DenseMap<int32_t, mlir::fmi3::VariableOp> varOps;
  // All variables sizes
  llvm::SmallVector<int64_t> sizes;

  llvm::SmallVector<int32_t> floats;
  llvm::SmallVector<mlir::Attribute> floats_dim;
  llvm::SmallVector<int32_t> ints;
  llvm::SmallVector<mlir::Attribute> ints_dim;
  llvm::SmallVector<int32_t> bools;
  llvm::SmallVector<mlir::Attribute> bools_dim;
  
  // Model States
  llvm::SmallVector<std::pair<llvm::StringRef, llvm::StringRef>> states;
  for(auto der : modelOp.getDerivativesMap().getDerivedVariables()){
    states.push_back({der.getRootReference(), modelOp.getDerivativesMap().getDerivative(der).value().getRootReference()});
  }

  // Time VariableOp
  llvm::SmallVector<int64_t> dim;
  std::string name = "time";
  variables[name] = 0;
  builder.setInsertionPointToEnd(moduleOp.getBody());
  builder.create<mlir::fmi3::VariableOp>(modelOp.getLoc(), 
  name, realType, builder.getI64ArrayAttr(dim), 0, mlir::fmi3::Causality::Independent, mlir::fmi3::Variability::Continuous);
  
  // startOp collection
  llvm::SmallVector<int32_t> unknowns;
  llvm::StringMap<StartOp> starts;
  modelOp.walk([&](StartOp startOp) {
    if(!startOp.getEach()){ // each already solved
      starts[startOp.getVariable().getRootReference()] = startOp;
    }
  });

  // Model VariableOp and StartOp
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
    varOps[i] = createVariableOp(builder, moduleOp, variable, i, start, isState, unknowns);
    
    // compute the size of the variable
    int64_t size = 1;
    for(auto dim : varOps[i].getDimensions().getAsRange<mlir::IntegerAttr>()){
      size*=dim.getInt();
    }
    sizes.push_back(size);
    llvm::TypeSwitch<mlir::Type>(variable.getType().getElementType())
      .Case<RealType>([&](auto t){
        floats.push_back(i);
        floats_dim.push_back(varOps[i].getDimensions());
      })
      .Case<IntegerType>([&](auto t){
        ints.push_back(i);
        ints_dim.push_back(varOps[i].getDimensions());
      })
      .Case<BooleanType>([&](auto t){
        bools.push_back(i);
        bools_dim.push_back(varOps[i].getDimensions());
      });
    // createVariableGetOp(builder, variable.getLoc(), variable, varOps[i]);
    // createVariableGetterOp(builder, variable.getLoc(), variable, varOps[i]);
    // createVariableSetterOp(builder, variable.getLoc(), variable, varOps[i]);
    ++i;      
  }

  // Model Variable Sizes
  builder.setInsertionPointToEnd(moduleOp.getBody());
  builder.create<mlir::fmi3::VariableSizesOp>(modelOp.getLoc(), builder.getI64ArrayAttr(sizes));

  // Model Variable Types
    builder.setInsertionPointToEnd(moduleOp.getBody());
    builder.create<mlir::fmi3::FloatVarsOp>(modelOp.getLoc(), builder.getI32ArrayAttr(floats), builder.getArrayAttr(floats_dim), realType); 
  
    builder.setInsertionPointToEnd(moduleOp.getBody());
    builder.create<mlir::fmi3::IntVarsOp>(modelOp.getLoc(), builder.getI32ArrayAttr(ints), builder.getArrayAttr(ints_dim), integerType); 
  
    builder.setInsertionPointToEnd(moduleOp.getBody());
    builder.create<mlir::fmi3::BoolVarsOp>(modelOp.getLoc(), builder.getI32ArrayAttr(bools), builder.getArrayAttr(bools_dim), builder.getI1Type()); 


  // Model State Variables and Derivatives
  for(auto der : states){
    builder.setInsertionPointToEnd(moduleOp.getBody());
    builder.create<mlir::fmi3::DerivativeOp>(modelOp.getLoc(), variables.lookup(der.second), variables.lookup(der.first));
    dynamics.push_back(variables.lookup(der.second));
  }


  // Model Outputs Variables
  if(!outputs.empty()){
    builder.setInsertionPointToEnd(moduleOp.getBody());
    builder.create<mlir::fmi3::OutputListOp>(modelOp.getLoc(), builder.getI32ArrayAttr(outputs)); 
    dynamics.append(outputs);
  }


  // Model Deps for unknown var
  llvm::SmallVector<EquationInstanceOp> initialEqs;
  llvm::SmallVector<EquationInstanceOp> dynamicEqs;
  llvm::DenseMap<int32_t, llvm::SmallSetVector<int32_t,1>> initialDependencies;
  llvm::DenseMap<int32_t, llvm::SmallSetVector<int32_t,1>> dynamicDependencies;

  modelOp.collectInitialEquations(initialEqs);
  modelOp.collectDynamicEquations(dynamicEqs);

  llvm::StringMap<llvm::SmallVector<IndexSet>> equationVarIndices;
  for (auto eq : initialEqs){
    equationVarIndices[eq.getMatch().name.getRootReference()].push_back(eq.getMatch().indices);
  }

  // // Check in SCC
  // for(auto initEq : initialEqs){
  //   SCCOp parent = initEq->getParentOfType<SCCOp>();
  //   // Store the variable references, if size > 1 -> eventual cycle set the variables from CalculatedParameter to Local
  //   llvm::SmallSetVector<int32_t, 1> vars;
  //   for(auto eq : parent.getOps<EquationInstanceOp>()){
  //     vars.insert(variables.lookup(eq.getMatch().name.getRootReference()));
  //   }
  //   // Cycle 
  //   if(vars.size()>1){
  //     for(auto vr : vars){
  //       if(varOps[vr].getCausality() == mlir::fmi3::Causality::CalculatedParameter){
  //         // Remove the variable from unknown -> consider it as local variable without dependencies (remove cycle deps)
  //         varOps[vr].setCausality(mlir::fmi3::Causality::Local);
  //         auto toRemove = std::find(unknowns.begin(), unknowns.end(), vr);
  //         unknowns.erase(toRemove);
  //       }
  //     }
  //   }   
  // }

  // Model Unknown Variables
  if(!unknowns.empty()){
    builder.setInsertionPointToEnd(moduleOp.getBody());
    builder.create<mlir::fmi3::InitialUnknownOp>(modelOp.getLoc(), builder.getI32ArrayAttr(unknowns)); 
  }
  
  
  // Create Init Deps Maps for unknowns
  for(auto unknown : unknowns){
    auto unknown_name = varOps.lookup(unknown).getName();
    // Collect Initial Deps
    for(auto initialEq : initialEqs){
      if(initialEq.getMatch().name.getRootReference() == unknown_name){
        for(auto varGet : initialEq.getTemplate().getOps<VariableGetOp>()){
          // add variables which get is present in the initial eq
          if(varGet.getVariable() != unknown_name){
            initialDependencies[unknown].insert(variables.lookup(varGet.getVariable().str()));
          }
          
        }
      }
    }
  }

  // Model Initial Dep
  
  // llvm::errs()<< "INITIAL DEP\n";
  for(auto unknown : unknowns){
    llvm::SmallSetVector<int32_t, 1> solvingDep;
    builder.setInsertionPointToEnd(moduleOp.getBody());
    // llvm::errs()<< "FIND DEP FOR " << unknown << "\n";
    solvingDep.insert(unknown);
    builder.create<mlir::fmi3::InitialDepOp>(modelOp.getLoc(), unknown, builder.getI32ArrayAttr(
      getInitialDependencies(unknown, initialDependencies, varOps, &solvingDep)));
  }

  // Create the initial Dependents Depependencies map
  DependentDepsMap initialDependents;
  if(mlir::failed(createDependentDepMap(modelOp, initialEqs, initialDependents))){
    return mlir::failure();
  }
  // Get the merged map for creating updateVarOps
  llvm::StringMap<DependencyMap> mergedMap = initialDependents.mergedIndicesMap();
  

  // Create InitialDependentComputationOp for each vr with dependent, call the initial eq of dependents
  llvm::SmallVector<int32_t> vrs;

  // // Create an initialDependentComputationOp to store all the initial condition function with dep
  DependencyMap allDeps;
  for(auto &[k, v] : mergedMap){
    vrs.push_back(variables[k]);
    allDeps.insertDepVars(v.lookupDepVars(k, true));
  }
  vrs.push_back(0);
  builder.setInsertionPointToEnd(moduleOp.getBody());
  auto eqOp = builder.create<mlir::fmi3::InitialDependentComputationOp>(
      modelOp.getLoc(), 0);
  mlir::OpBuilder::InsertionGuard guard(builder);
  builder.createBlock(&eqOp.getBodyRegion());
  for(auto dep : allDeps.lookupDepVars("", false)){
    builder.create<mlir::fmi3::VariableUpdateOp>(modelOp.getLoc(), dep.varName, dep.indices);
  }

  // sort the value references
  llvm::sort(vrs);

  for(auto vr : llvm::drop_begin(vrs)){
    auto varName = varOps.lookup(vr).getName();
    // dependents.push_back(builder.getI32ArrayAttr(initialDependent.lookup(k).takeVector()));
    builder.setInsertionPointToEnd(moduleOp.getBody());
    auto eqOp = builder.create<mlir::fmi3::InitialDependentComputationOp>(
      modelOp.getLoc(), vr);
    mlir::OpBuilder::InsertionGuard guard(builder);
    builder.createBlock(&eqOp.getBodyRegion());
    for(auto dep : mergedMap.lookup(varName).lookupDepVars(varName, true)){
      // use variable name and indices -> updated then in UpdateFMI3Info to equation name and indices
      builder.create<mlir::fmi3::VariableUpdateOp>(modelOp.getLoc(), dep.varName, dep.indices);
    }
  }

  
  
  // Create InitialDependentOp: list of vrs which have dependent vrs
  builder.setInsertionPointToEnd(moduleOp.getBody());
  builder.create<mlir::fmi3::InitialDependentOp>(modelOp.getLoc(), builder.getI32ArrayAttr(vrs));//, builder.getArrayAttr(dependents));

  // Collect Dynamic Deps
  for(auto dynamicEq : dynamicEqs) {
    auto name = dynamicEq.getMatch().name.getRootReference();
    for(auto varGet : dynamicEq.getTemplate().getOps<VariableGetOp>()){
      // add variables which get is present in the dynamic eq
      if(varGet.getVariable() != name){
        dynamicDependencies[variables.lookup(name)].insert(variables.lookup(varGet.getVariable().str()));
      }
    }
  }
  

  
  // llvm::errs()<< "DYNAMIC DEP\n";
  // Model Dynamic Dep
  for(auto dynamic : dynamics){
    
    llvm::SmallSetVector<int32_t, 1> solvingDep;
    solvingDep.insert(dynamic);
    // if(varOps.lookup(dynamic).getCausality()==mlir::fmi3::Causality::Output)
    builder.setInsertionPointToEnd(moduleOp.getBody());
    builder.create<mlir::fmi3::DynamicDepOp>(modelOp.getLoc(), dynamic, builder.getI32ArrayAttr(
      getDynamicDependencies(dynamic, dynamicDependencies, varOps, &solvingDep)));
  }

  return mlir::success();
}

std::string InsertFMI3InfoPass::getTime(){
    llvm::sys::TimePoint<> time = std::chrono::system_clock::now();
    std::string date = llvm::formatv("{0:%Y-%m-%dT%H:%M:%SZ}", time).str();
    return date;
  }

std::string InsertFMI3InfoPass::generateInstantiationToken(llvm::StringRef modelName){
    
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

mlir::fmi3::VariableOp InsertFMI3InfoPass::createVariableOp(mlir::OpBuilder &builder, mlir::ModuleOp moduleOp, VariableOp var, int index, StartOp start, bool isState, llvm::SmallVector<int32_t> &unknowns){
  builder.setInsertionPointToEnd(moduleOp.getBody());
  auto varOp = builder.create<mlir::fmi3::VariableOp>(var.getLoc(),
    var.getSymName(), getType(builder, var), builder.getI64ArrayAttr(getDimensions(var)),
    index, getCausality(var), getVariability(var)
  );
  // startOp
  if(!start.getImplicit()){
    mlir::Block &block = start.getBodyRegion().front();
    // check first Operand of the last YieldOp (if ConstantOp OK)
    auto op = mlir::dyn_cast<YieldOp>(block.getTerminator());
    // add start attr only if constant type
    if(auto c = op.getOperand(0).getDefiningOp<ConstantOp>()){ 
      // local or output with start value -> initial=exact <- Parameters, Input
      varOp.setIsExactInitial(true);
      builder.setInsertionPointToEnd(moduleOp.getBody());
      builder.create<mlir::fmi3::StartOp>(var.getLoc(),
        index, getType(builder, var), 
        getStartValuesAttr(builder, c.getValue()));
      return varOp;
    }else if(var.isParameter()){
      // change parameter to calculatedParameter (if no ConstantOp)
      varOp.setCausality(mlir::fmi3::Causality::CalculatedParameter);
    }
  }else{ // check if is algebraic
    if(getCausality(var)==mlir::fmi3::Causality::Local && !isState){
      varOp.setIsAlgebraic(true);
    }
  }
  // add in unknowns the vars without start value
  unknowns.push_back(index);
  return varOp;
}  

// void InsertFMI3InfoPass::createVariableSetterOp(mlir::OpBuilder &builder, mlir::Location loc, VariableOp varOp, mlir::fmi3::VariableOp var){

//   // Setter: TensorType arg
//   // if(tensorMode){
//   // llvm::SmallVector<int64_t> shape;
//   // for(auto dim : var.getDimensions().getAsRange<mlir::IntegerAttr>()){
//   //   shape.push_back(dim.getInt());
//   // }
//   // mlir::Type inputType = varOp.getType().isScalar()? var.getType() : mlir::RankedTensorType::get(shape, var.getType());

  
//   // auto functionOp = builder.create<mlir::fmi3::VariableSetterOp>(
//   //     loc, ("fmi3_setter_"+std::to_string(var.getValueReference())), builder.getFunctionType(inputType, builder.getI1Type()));

//   // mlir::Block *entryBlock = functionOp.addEntryBlock();
//   // builder.setInsertionPointToStart(entryBlock);

//   // builder.create<QualifiedVariableSetOp>(loc, varOp, functionOp.getArgument(0));
//   // mlir::Value res = builder.create<ConstantOp>(loc, builder.getBoolAttr(true));
//   // builder.create<mlir::fmi3::ReturnOp>(loc, res);
//   // }else
//   {
//   llvm::SmallVector<int64_t> shape;
//   for(auto dim : var.getDimensions().getAsRange<mlir::IntegerAttr>()){
//     shape.push_back(dim.getInt());
//   }
//   mlir::MemRefType variableMemRefType = mlir::MemRefType::get(shape, var.getType());
//   auto funcOp = builder.create<mlir::fmi3::VariableSetterOp>(
//         loc, "fmi3_setter_"+std::to_string(var.getValueReference()),
//         builder.getFunctionType(variableMemRefType, builder.getI1Type()));
  
//   // if the variable has variability constant, it can't be set (also calculatedParameters which change only when the relative parameters change)
//   mlir::Block *entryBlock = funcOp.addEntryBlock();
//   builder.setInsertionPointToStart(entryBlock);
//   auto writeOp = builder.create<mlir::fmi3::CopyInOp>(loc, builder.getI1Type(),
//           entryBlock->getArgument(0), var.getValueReferenceAttr(), mlir::TypeAttr::get(variableMemRefType));
//   if(var.getVariability()==mlir::fmi3::Variability::Constant || var.getVariability()==mlir::fmi3::Variability::calculatedParameter){
//     writeOp.setIsConstant(true);
//   }
//   builder.create<mlir::fmi3::ReturnOp>(loc, writeOp.getResult());
//   builder.setInsertionPointAfter(funcOp);
//   }
  
// }

// void InsertFMI3InfoPass::createVariableGetterOp(mlir::OpBuilder &builder, mlir::Location loc, VariableOp varOp, mlir::fmi3::VariableOp var){

//   llvm::SmallVector<int64_t> shape;
//   for(auto dim : var.getDimensions().getAsRange<mlir::IntegerAttr>()){
//     shape.push_back(dim.getInt());
//   }
//   mlir::MemRefType variableMemRefType = mlir::MemRefType::get(shape, var.getType());
//   auto funcOp = builder.create<mlir::fmi3::VariableGetterOp>(
//         loc, "fmi3_getter_"+std::to_string(var.getValueReference()),
//         builder.getFunctionType(variableMemRefType, builder.getI1Type()));
  
//   mlir::Block *entryBlock = funcOp.addEntryBlock();

//   builder.setInsertionPointToStart(entryBlock);
//   auto readOp = builder.create<mlir::fmi3::CopyFromOp>(loc, builder.getI1Type(),
//         var.getValueReferenceAttr(), entryBlock->getArgument(0), mlir::TypeAttr::get(variableMemRefType));
//   builder.create<mlir::fmi3::ReturnOp>(loc, readOp.getResult());
//   builder.setInsertionPointAfter(funcOp);
  
// }

// void InsertFMI3InfoPass::createVariableGetOp(mlir::OpBuilder &builder, mlir::Location loc, VariableOp varOp, mlir::fmi3::VariableOp var){

//   // to store the info about variable reference get after lowering 
  
//   auto getOp = builder.create<mlir::fmi3::GetVariableOp>(
//         loc, var.getValueReferenceAttr());
  
//   mlir::OpBuilder::InsertionGuard guard(builder);
//   builder.createBlock(&getOp.getBodyRegion());
//   builder.create<QualifiedVariableGetOp>(loc, varOp);
//   builder.setInsertionPointAfter(getOp);
  
// }


mlir::Type InsertFMI3InfoPass::getType(mlir::OpBuilder &builder, VariableOp var){
  return llvm::TypeSwitch<mlir::Type, mlir::Type>(
      var.getType().getElementType()
    ).Case<RealType>([&](auto t){return realType;})
    .Case<IntegerType>([&](auto t){return integerType;})
    .Case<BooleanType>([&](auto t){return builder.getI1Type();})
    .Default([&](auto t){ 
      var.getType().getElementType().dump(); 
      return realType;});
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

// TODO: NEED to fix the type for the start values. Now it gets the start values as 64 bit-width
mlir::Attribute InsertFMI3InfoPass::getStartValuesAttr(mlir::OpBuilder &builder, const mlir::TypedAttr &valueAttr){
  return llvm::TypeSwitch<mlir::Type, mlir::Attribute>(valueAttr.getType())
    .Case<RealType>([&](auto t) {
      auto value = mlir::dyn_cast<RealAttr>(valueAttr).getValue();
      return builder.getFloatAttr(builder.getF64Type(), value);
    })
    .Case<IntegerType>([&](auto t) {
      auto value = mlir::dyn_cast<IntegerAttr>(valueAttr).getValue();
      return builder.getIntegerAttr(builder.getI64Type(), value.getSExtValue());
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
                                                  builder.getI64Type());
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

llvm::SmallVector<int32_t> InsertFMI3InfoPass::getInitialDependencies(int32_t var, const llvm::DenseMap<int32_t, llvm::SmallSetVector<int32_t,1>> &initialDependencies, const llvm::DenseMap<int32_t, mlir::fmi3::VariableOp> &varOps, llvm::SmallSetVector<int32_t, 1> *workingDep){
  llvm::SmallSetVector<int32_t, 1> dependencies;
  auto deps = initialDependencies.lookup(var);
  if(!deps.empty()){
    for(auto dep : deps){
      // llvm::errs() << "IN DEPS LOOP: " << var << "HAS DEPENDENCIES\n";
      auto depVar = varOps.lookup(dep);
      
      if(initialDependencies.lookup(dep).empty() || (depVar.getVariability() == mlir::fmi3::Variability::Constant)){
       //|| (depVar.getCausality() == mlir::fmi3::Causality::Local)){ // no CalculatedParameters with cycle dep (now as Local)
        // llvm::errs() << "IN DEPS LOOP: " << dep << "IS A DEPENDENCY\n";
        // do not add variable without exact initial value
        if(depVar.getIsExactInitial()) {
          dependencies.insert(dep);
        }
      }else{
        // llvm::errs() << "IN DEPS LOOP: " << dep << "IS A DEPENDENCY WITH PARENT DEPENDENCIES\n";
        if(workingDep->insert(dep)){ // if the dep is never solved before
          
          if(depVar.getCausality() != mlir::fmi3::Causality::CalculatedParameter){
            auto parentDep = getInitialDependencies(dep, initialDependencies, varOps, workingDep);
            // do not solve calculatedParameter's dependencies (for XML)
            dependencies.insert(parentDep.begin(), parentDep.end());
          }
        }
      }
    }
  }
  return dependencies.takeVector();
}

llvm::SmallVector<int32_t> InsertFMI3InfoPass::getDynamicDependencies(int32_t var, const llvm::DenseMap<int32_t, llvm::SmallSetVector<int32_t,1>> &dynamicDependencies, const llvm::DenseMap<int32_t, mlir::fmi3::VariableOp> &varOps, llvm::SmallSetVector<int32_t, 1> *workingDep){
 llvm::SmallSetVector<int32_t, 1> dependencies;
  auto deps = dynamicDependencies.lookup(var);
  if(!deps.empty()){
    for(auto dep : deps){
      // llvm::errs() << "IN DEPS LOOP: " << var << "HAS DEPENDENCIES\n";
      auto depVar = varOps.lookup(dep);
      // if the dep cannot be inserted (already met at leat once check if it can be added)
      if(!(workingDep->insert(dep)) || dynamicDependencies.lookup(dep).empty()){
        // llvm::errs() << "IN DEPS LOOP: " << dep << "IS A DEPENDENCY\n";
        // dependecy to state variable / input 
        if(((depVar.getCausality()==mlir::fmi3::Causality::Local && depVar.getVariability()!=mlir::fmi3::Variability::Fixed) || depVar.getCausality()==mlir::fmi3::Causality::Input) && !depVar.getIsAlgebraic()) {
          // llvm::errs() << "IN DEPS LOOP: " << dep << "CAN BE ADDED\n";
          dependencies.insert(dep);
        }
      }else{
        // llvm::errs() << "IN DEPS LOOP: " << dep << "IS A DEPENDENCY WITH PARENT DEPENDENCIES\n";
        auto parentDep = getDynamicDependencies(dep, dynamicDependencies, varOps, workingDep);
        dependencies.insert(parentDep.begin(), parentDep.end());
      }
    }
  }
  return dependencies.takeVector();
}

mlir::LogicalResult InsertFMI3InfoPass::createDependentDepMap(ModelOp modelOp, llvm::SmallVector<EquationInstanceOp> &initialEqs, DependentDepsMap &initialDependentDeps){
  

  // // VARIABLE DEPENDENCIES NO SPECIFIC INDICES (original)

  // using DependencyGraph = marco::modeling::ArrayVariablesDependencyGraph<
  //   VariableBridge *, EquationBridge *,
  //   marco::modeling::dependency::SingleEntryDigraph<
  //       marco::modeling::internal::dependency::ArrayVariable<
  //           VariableBridge *>>>;

  // using DependencyGraphBase = typename DependencyGraph::Base;

  // // Create the dependency graph.
  // auto baseGraph = std::make_shared<DependencyGraphBase>();
  // DependencyGraph graph(&getContext(), baseGraph);

  // auto storage = bridge::Storage::create();
  // llvm::SmallVector<VariableBridge *> variablePtrs;

  // llvm::DenseMap<mlir::SymbolRefAttr, DependencyGraph::VariableDescriptor>
  //     variableDescriptors;

  // llvm::SmallVector<EquationBridge *> equationPtrs;

  // mlir::SymbolTableCollection symbolTableCollection;

  // for (VariableOp variableOp : modelOp.getVariables()) {
  //   auto &bridge = storage->addVariable(variableOp);
  //   variablePtrs.push_back(&bridge);
  // }

  // for (EquationInstanceOp equation : initialEqs) {
  //   auto &bridge =
  //       storage->addEquation(static_cast<int64_t>(equationPtrs.size()),
  //                            equation, symbolTableCollection);

  //   if (auto variableAccessAnalysis = getVariableAccessAnalysis(
  //           equation.getTemplate(), symbolTableCollection)) {
  //     bridge.setAccessAnalysis(*variableAccessAnalysis);
  //   }

  //   equationPtrs.push_back(&bridge);
  // }

  // for (VariableBridge *variable : variablePtrs) {
  //   variableDescriptors[variable->getName()] = graph.addVariable(variable);
  // }

  // graph.addEquations(equationPtrs);
  
  // {
  //   llvm::errs() << "EDEGS:\n";
  //   for(auto edgeDesc : baseGraph->getEdges()){
  //     const auto &to = (*baseGraph)[edgeDesc.to];
  //     const auto &from = (*baseGraph)[edgeDesc.from];
  //     llvm::errs() << "From:" << from.getProperty()->getName() << " to " << to.getProperty()->getName() << "\n";
  //   }
  //   llvm::errs() << "OUTGOING EDEGS:\n";
  //   for(auto vertex : llvm::make_range(baseGraph->verticesBegin(), baseGraph->verticesEnd())){
  //     llvm::errs() << " from " << (*baseGraph)[vertex].getProperty()->getName()  << ":\n";
  //     for(auto edgeDesc : llvm::make_range(baseGraph->outgoingEdgesBegin(vertex), baseGraph->outgoingEdgesEnd(vertex))){
  //       const auto &to = (*baseGraph)[edgeDesc.to];
  //       const auto &from = (*baseGraph)[edgeDesc.from];
  //       llvm::errs() << "From:" << from.getProperty()->getName() << " to " << to.getProperty()->getName() << "\n";
  //     }
  //   }
  // }

  // TRY USING DEPENDENCY GRAPH 

  auto storage = bridge::Storage::create();
  llvm::SmallVector<EquationBridge *> equationPtrs;
  mlir::SymbolTableCollection symbolTableCollection;


  for (VariableOp variableOp : modelOp.getVariables()) {
    storage->addVariable(variableOp);
  }

  for (EquationInstanceOp equation : initialEqs) {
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

  DependencyGraph dependencyGraph(&getContext());
  dependencyGraph.addEquations(equationPtrs);


  {

    for(const auto &scc : dependencyGraph.getSCCs()){
      for (const auto &sccElement : scc) {
        const auto &equation = dependencyGraph[*sccElement];
        const IndexSet &indices = sccElement.getIndices();

        // llvm::errs() << "EQ. " << equation->getId() << ":\n";

        llvm::SmallVector<VariableAccess> accesses;
        llvm::SmallVector<VariableAccess> writeAccesses;
        llvm::SmallVector<VariableAccess> readAccesses;

        if (mlir::failed(
              equation->getOp().getAccesses(accesses, symbolTableCollection))) {
          return mlir::failure();
        }

        if (mlir::failed(equation->getOp().getWriteAccesses(
              writeAccesses, symbolTableCollection, accesses))) {
          return mlir::failure();
        }

        if (mlir::failed(equation->getOp().getReadAccesses(
              readAccesses, symbolTableCollection, accesses))) {
          return mlir::failure();
        }

        for(auto access : writeAccesses){
          auto writeIndices = equation->getOp().getMatch().indices;
          // llvm::errs() << access.getVariable().getRootReference() << " matched " << equation->getOp().getMatch().name <<  " indices: " << writeIndices << "\n";
          // TRIED writeIndices one by one -> the same array dep
          // for(auto index : writeIndices){
          //   llvm::errs() << "writeIndex: " << index << "\n";
          //   IndexSet writeIndex(index);
          //   for(auto readAccess : readAccesses) {
          //     auto eqIndices = access.getAccessFunction().inverseMap(writeIndex, equation->getIndices());
          //     auto readIndices = readAccess.getAccessFunction().map(eqIndices);
          //     llvm::errs() << readAccess.getVariable() << " indices: " << readIndices << "\n";
          //     initialDependentDeps[readAccess.getVariable().getRootReference()][readIndices].insertDepVar(access.getVariable().getRootReference(), writeIndex);
          //   }

          // }

          // use directly the entire indexSet
          for(auto readAccess : readAccesses) {
            IndexSet readIndices;
            // if(!indices.empty() && !writeIndices.empty()){
            //   auto eqIndices = access.getAccessFunction().inverseMap(writeIndices, indices);
            //   readIndices = readAccess.getAccessFunction().map(eqIndices);
            // }else 
            {
              readIndices = readAccess.getAccessFunction().map(indices);
            }
            // llvm::errs() << readAccess.getVariable() << " indices: " << readIndices << "\n";
            initialDependentDeps.addDep(DepVar{readAccess.getVariable().getRootReference(), readIndices}, DepVar{access.getVariable().getRootReference(), writeIndices});
            
          }
        }

      }
    }
  
    for(auto &[k, v] : initialDependentDeps.getMap()){
      llvm::errs() << "VAR " << k << ": \n";
      for(auto &[varIndices, depMap] : v){
        llvm::errs() << " INDICES " << varIndices << " has dependents: \n";
        for(auto dep : depMap.allDepVars()){
          auto depedentIndices = depMap.lookupDepVarIndices(dep);
          llvm:: errs() << "  " << dep << " " << depedentIndices << "\n";
        }
      }
    }
    
    // transitive closure
    initialDependentDeps.findAllDependencies();

    llvm::errs() << "PRINT DEPS AFTER TRANSITIVE CLOSURE\n";
    for(auto &[k, v] : initialDependentDeps.getMap()){
      llvm::errs() << "VAR " << k << ": \n";
      for(auto &[varIndices, depMap] : v){
        llvm::errs() << " INDICES " << varIndices << " has dependents: \n";
        for(auto dep : depMap.allDepVars()){
          auto depedentIndices = depMap.lookupDepVarIndices(dep);
          llvm:: errs() << "  " << dep << " " << depedentIndices << "\n";
        }
      }
    }
  }
  return mlir::success();
}

std::optional<std::reference_wrapper<VariableAccessAnalysis>>
InsertFMI3InfoPass::getVariableAccessAnalysis(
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


namespace mlir::bmodelica {

std::unique_ptr<mlir::Pass> createInsertFMI3InfoPass() {
  return std::make_unique<InsertFMI3InfoPass>();
}  
} // namespace mlir::bmodelica