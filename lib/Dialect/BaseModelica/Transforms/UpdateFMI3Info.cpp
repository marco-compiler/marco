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
  IndexSet findEquationIndices(IndexSet allEqIndices, IndexSet writtenVarIndices, IndexSet interestedVarIndices);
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

    // convert the variableUpdateOps to the relative EquationCallOp
    for(auto sBlockOp : scheduledBlocks){
      // llvm::errs() << "writtenVariables size = " << sBlockOp.getWrittenVariables().size() << "\n";
      moduleOp.walk([&](mlir::fmi3::InitialDependentComputationOp initialDep){
        // if(initialDep.getValueReference() == 0){
        //   initialDepCompForAll = initialDep;
        // }
        bool found{false};
        sBlockOp.walk([&](mlir::Operation* op){
          initialDep.walk([&](mlir::fmi3::VariableUpdateOp vrUpdateOp){
            for(auto var : sBlockOp.getWrittenVariables()){
              if(auto eqOp = mlir::dyn_cast<EquationCallOp>(op)){
                if(vrUpdateOp.getVariableName() == var.name.getRootReference()){
                  if(vrUpdateOp.getVariableIndices().contains(var.indices)) {
                    builder.setInsertionPointToEnd(initialDep.getBody());
                    IndexSet eqIndices = eqOp.getIndices();
                    builder.create<mlir::fmi3::EquationCallOp>(modelOp.getLoc(), eqOp.getCallee(), eqIndices);
                    if(var.indices == vrUpdateOp.getVariableIndices()){
                      vrUpdateOp.erase();
                    } else {
                      vrUpdateOp.setVariableIndices(vrUpdateOp.getVariableIndices() - var.indices);
                    }
                    break;
                  } else { // TODO : another possible case when vrUpdateOp have var indices containing only part of indices of the written var (not considered using array dep)

                    IndexSet interestedIndices = vrUpdateOp.getVariableIndices().intersect(var.indices);
                    
                    llvm::errs() << "IN ELSE\n";
                    // check if intersection not empty
                    if(!interestedIndices.empty() || var.indices.empty()){
                      builder.setInsertionPointToEnd(initialDep.getBody());

                      IndexSet eqIndices = findEquationIndices(eqOp.getIndices(), var.indices, interestedIndices);

                      builder.create<mlir::fmi3::EquationCallOp>(modelOp.getLoc(), eqOp.getCallee(), eqIndices);

                      if(var.indices.contains(vrUpdateOp.getVariableIndices())){
                        llvm::errs() << "var.indices " << var.indices << " CONTAINS vrUpdateOp.getVariableIndices() " << vrUpdateOp.getVariableIndices() <<"\n";
                        vrUpdateOp.erase();
                      }else {
                        llvm::errs() << "var.indices " << var.indices << " NOT CONTAINS vrUpdateOp.getVariableIndices() " << vrUpdateOp.getVariableIndices() <<"\n";
                        vrUpdateOp.setVariableIndices(vrUpdateOp.getVariableIndices() - interestedIndices);
                      }
                    }
                    break;
                  }
                } 
              
              }else if(auto callOp = mlir::dyn_cast<CallOp>(op)){
                if(vrUpdateOp.getVariableName() == var.name.getRootReference() && var.indices.contains(vrUpdateOp.getVariableIndices())){
                  if(!found){
                    builder.setInsertionPointToEnd(initialDep.getBody());
                    builder.clone(*callOp);
                    found = true;

                  }
                  vrUpdateOp.erase();
                }
              }
            }
          });
        }); 
        
      });
    }
  }
  
  return mlir::success();
}

IndexSet UpdateFMI3InfoPass::findEquationIndices(IndexSet allEqIndices, IndexSet writtenVarIndices, IndexSet interestedVarIndices){
  
  IndexSet eqIndices;
  
  if(interestedVarIndices.compare(writtenVarIndices)){
    auto varIt = interestedVarIndices.begin();
    for (auto [i, v] : llvm::enumerate(llvm::zip(writtenVarIndices, allEqIndices))){
      auto [varIndex, eqIndex] = v;
      if(varIndex == (*varIt)){
        eqIndices += eqIndex;
        ++varIt;
        if((*varIt).compare(*(interestedVarIndices.end()))){
          break;
        }
      }
    }
  } else {
    eqIndices = allEqIndices;
  }
  return eqIndices;
}

namespace mlir::bmodelica {

std::unique_ptr<mlir::Pass> createUpdateFMI3InfoPass() {
  return std::make_unique<UpdateFMI3InfoPass>();
}  
} // namespace mlir::bmodelica