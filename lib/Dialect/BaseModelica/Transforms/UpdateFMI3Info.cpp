#define DEBUG_TYPE "update-fmi3-info"

#include "marco/Dialect/BaseModelica/Transforms/UpdateFMI3Info.h"
#include "marco/Dialect/BaseModelica/IR/Dialect.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "marco/Dialect/FMI3/IR/Dialect.h"
#include "llvm/Support/Debug.h"
#include "llvm/ADT/SetVector.h"

#include <random>


namespace mlir::bmodelica {
#define GEN_PASS_DEF_UPDATEFMI3INFOPASS
#include "marco/Dialect/BaseModelica/Transforms/Passes.h.inc"
} // namespace mlir::bmodelica

using namespace ::mlir::bmodelica;

namespace {
class UpdateFMI3InfoPass 
: public mlir::bmodelica::impl::UpdateFMI3InfoPassBase<UpdateFMI3InfoPass> {
  mlir::Type realType, integerType;

public:
  using UpdateFMI3InfoPassBase::UpdateFMI3InfoPassBase;

  void runOnOperation() override;
  mlir::LogicalResult processModelOp(ModelOp modelOp);
};
} // namespace


void UpdateFMI3InfoPass::runOnOperation() {
  llvm::SmallVector<ModelOp,1> modelOps;
  walkClasses(getOperation(), [&](mlir::Operation *op) {
    if (auto modelOp = mlir::dyn_cast<ModelOp>(op)) {
      modelOps.push_back(modelOp);
    }
  });

  for (ModelOp modelOp : modelOps) {
    if (mlir::failed(processModelOp(modelOp))) {
      return signalPassFailure();
    }
  }
}

mlir::LogicalResult UpdateFMI3InfoPass::processModelOp(ModelOp modelOp) {
  
  auto moduleOp = modelOp->getParentOfType<mlir::ModuleOp>();
  mlir::OpBuilder builder(moduleOp);
  // Model Deps for unknown var
  llvm::SmallVector<InitialOp> initials;

  mlir::SymbolTableCollection symbolTableCollection;

  ScheduleOp ic;
  // Lookup the IC model
  ic = symbolTableCollection.getSymbolTable(modelOp).lookup<ScheduleOp>("ic");
  if(ic){
    // Map the variable name to the equationName, variableIndices, equationIndices
    llvm::StringMap<llvm::SmallVector<std::pair<std::pair<mlir::StringRef, IndexSet>, IndexSet>>> startEqs;
    llvm::SmallVector<ScheduleBlockOp> scheduledBlocks;
    llvm::DenseMap<llvm::StringRef, llvm::SmallVector<IndexSet>> writtenVars;
    // mlir::fmi3::InitialDependentComputationOp initialDepCompForAll;
    
    
    ic.walk([&](InitialOp initial){
      initial.walk([&](ScheduleBlockOp op){
        // Add all blocks with readVars not empty (have dependencies)
        if(!op.getReadVariables().empty()){
          
          scheduledBlocks.push_back(op);
          for(auto var : op.getWrittenVariables()){
            writtenVars[var.name.getRootReference()].push_back(var.indices);
          }
        }
      });
    });
    
    // conver the indexSet of the variableUpdateOps to the indexSet
    moduleOp.walk([&](mlir::fmi3::InitialDependentComputationOp initialDep){
      llvm::StringMap<llvm::SmallVector<mlir::fmi3::VariableUpdateOp>> notFoundVars;
      initialDep.walk([&](mlir::fmi3::VariableUpdateOp varUpOp){
        bool found = false;
        for(auto indices : writtenVars.lookup(varUpOp.getVariableName())){
          if(varUpOp.getVariableIndices() == indices){
            found = true;
            break;
          }
        }
        if(!found){
          notFoundVars[varUpOp.getVariableName()].push_back(varUpOp);
        }
      });
      if(!notFoundVars.empty()){
        for(auto varName : notFoundVars.keys()){
          auto writtenVarIndices = writtenVars.lookup(varName);
          if(writtenVarIndices.size() == 1){ // if size == 1 no need check indexSet
            for(auto varUpOp : llvm::enumerate(notFoundVars.lookup(varName))){
              if(varUpOp.index() == 0){
                varUpOp.value().setVariableIndices(writtenVarIndices[0]);
              }else{
                varUpOp.value().erase();
              }
            }
          }else{
            for(auto writtenVarIndex : writtenVarIndices){
              int count = 0;
              for(auto varUpOp : llvm::enumerate(notFoundVars.lookup(varName))){
                if(writtenVarIndex.contains(varUpOp.value().getVariableIndices())){
                  if(count == 0){
                    varUpOp.value().setVariableIndices(writtenVarIndex);
                  }else{
                    varUpOp.value().erase();
                  }
                  count++;
                }
              }
            }
          }
        }
      }
    });


    // convert the variableUpdateOps to the relative EquationCallOp
    for(auto sBlockOp : scheduledBlocks){
      // llvm::errs() << "writtenVariables size = " << sBlockOp.getWrittenVariables().size() << "\n";
      auto var = sBlockOp.getWrittenVariables().front();
      moduleOp.walk([&](mlir::fmi3::InitialDependentComputationOp initialDep){
        // if(initialDep.getValueReference() == 0){
        //   initialDepCompForAll = initialDep;
        // }
        bool found{false};
        sBlockOp.walk([&](mlir::Operation* op){
          initialDep.walk([&](mlir::fmi3::VariableUpdateOp vrUpdateOp){
            if(auto eqOp = mlir::dyn_cast<EquationCallOp>(op)){
                if(vrUpdateOp.getVariableName() == var.name.getRootReference() && var.indices.contains(vrUpdateOp.getVariableIndices())){
                  builder.setInsertionPointToEnd(initialDep.getBody());
                  builder.create<mlir::fmi3::EquationCallOp>(modelOp.getLoc(), eqOp.getCallee(), eqOp.getIndices());
                  vrUpdateOp.erase();
                  found = true;
                }
            }else if(auto callOp = mlir::dyn_cast<CallOp>(op)){
              if(vrUpdateOp.getVariableName() == var.name.getRootReference() && var.indices.contains(vrUpdateOp.getVariableIndices())){
                builder.setInsertionPointToEnd(initialDep.getBody());
                builder.clone(*callOp);
                vrUpdateOp.erase();
                found = true;
              }
            }
          });
          // erase the rest op having variable in writtenVariable
          if(sBlockOp.getWrittenVariables().size()>1 && found){
            for(auto writtenVar : sBlockOp.getWrittenVariables()){
              initialDep.walk([&](mlir::fmi3::VariableUpdateOp vrUpdateOp){
                if(vrUpdateOp.getVariableName() == writtenVar.name.getRootReference() && writtenVar.indices.contains(vrUpdateOp.getVariableIndices())){
                  vrUpdateOp.erase();
                }
              });
            }
          }
        }); 
        
      });
    }
  
    
    // // create a InitialDependentComputationOp which contains all the initial condition functions
    // for(auto sBlockOp : scheduledBlocks){
    //   sBlockOp.walk([&](mlir::Operation* op){
    //     if(auto eqOp = mlir::dyn_cast<EquationCallOp>(op)){
    //           builder.setInsertionPointToEnd(initialDepCompForAll.getBody());
    //           builder.create<mlir::fmi3::EquationCallOp>(modelOp.getLoc(), eqOp.getCallee(), eqOp.getIndices());
    //     }else if(auto callOp = mlir::dyn_cast<CallOp>(op)){
    //         builder.setInsertionPointToEnd(initialDepCompForAll.getBody());
    //         builder.clone(*callOp);
    //     }
    //   });
    // }
  }
  
  return mlir::success();
}

namespace mlir::bmodelica {

std::unique_ptr<mlir::Pass> createUpdateFMI3InfoPass() {
  return std::make_unique<UpdateFMI3InfoPass>();
}  
} // namespace mlir::bmodelica