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
  void createEquationCallOp(mlir::OpBuilder &builder, EquationCallOp eqOp, IndexSet eqIndices,
    mlir::fmi3::UpdateICOp fmi3IC, ModelOp modelOp, mlir::fmi3::VariableInitialDepOp varInitialDeps);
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
  mlir::SymbolTableCollection symbolTableCollection;

  ScheduleOp ic;
  // Lookup the IC model
  ic = symbolTableCollection.getSymbolTable(modelOp).lookup<ScheduleOp>("ic");
  if(ic){
    llvm::SmallVector<ScheduleBlockOp> scheduledBlocks;
    llvm::DenseMap<llvm::StringRef, llvm::SmallVector<IndexSet>> writtenVars;
    llvm::SmallVector<mlir::fmi3::VariableInitialDepOp> initialDeps;
    // mlir::fmi3::InitialDependentComputationOp initialDepCompForAll;
    
    // collect all variable initial deps
    moduleOp.walk([&](mlir::fmi3::VariableInitialDepOp initialDep){
      initialDeps.push_back(initialDep);
    });
    
    
    ic.walk([&](InitialOp initial){
      initial.walk([&](ScheduleBlockOp op){
        // Add all blocks with readVars not empty (have dependencies)
        if(!op.getReadVariables().empty()){
          scheduledBlocks.push_back(op);
          // collect all writtenVars and their indices
          for(auto var : op.getWrittenVariables()){
            writtenVars[var.name.getRootReference()].push_back(var.indices);
          }
        }
      });
    });

    builder.setInsertionPointToEnd(moduleOp.getBody());
    // store all the eq and function name in fm3::UpdateICOp 
    auto fmi3IC = builder.create<mlir::fmi3::UpdateICOp>(modelOp.getLoc());
    mlir::OpBuilder::InsertionGuard guard(builder);
    builder.createBlock(&fmi3IC.getBodyRegion());
    int sBlockIndex {0};
    for(auto sBlockOp : scheduledBlocks){
      // llvm::errs() << "writtenVariables size = " << sBlockOp.getWrittenVariables().size() << "\n";
        // if(initialDep.getValueReference() == 0){
        //   initialDepCompForAll = initialDep;
        // }
        sBlockIndex++;
        bool found{false};
        sBlockOp.walk([&](mlir::Operation* op){
          if(!mlir::isa<ScheduleBlockOp>(op)){
            llvm::errs() << op->getName() << "\n";
            for(auto var : sBlockOp.getWrittenVariables()){
              int varIntialDepsIndex {0};
              Variable foundVar{var.name, {}};
              for(auto it = initialDeps.begin(); it != initialDeps.end();){
                auto varInitialDeps = *it;
                varIntialDepsIndex++;
                llvm::errs() << "NOT EMPTY INITIAL CONDITIONS DEPS: scheduledBlock" << sBlockIndex << " VID " << varIntialDepsIndex << " \n";
                if(auto eqOp = mlir::dyn_cast<EquationCallOp>(op)){
                  if(varInitialDeps.getVarName() == var.name.getRootReference()){
                    llvm::errs() << "FOUND MATCH VAR " << varInitialDeps.getVarName() << varInitialDeps.getVarIndices() << "\n";
                    if(var.indices == varInitialDeps.getVarIndices() || varInitialDeps.getVarIndices().contains(var.indices)) {
                      
                      llvm::errs() << "CREATING EQ CALL\n";

                      // builder.setInsertionPointToEnd(fmi3IC.getBody());
                      // IndexSet eqIndices = eqOp.getIndices();
                      // // create condition op and its blockRegion
                      // auto cond = builder.create<mlir::fmi3::UpdateConditionOp>(modelOp.getLoc(), varInitialDeps.getDeps());
                      // mlir::OpBuilder::InsertionGuard guard(builder);
                      // builder.createBlock(&cond.getBodyRegion());
                      // builder.setInsertionPointToEnd(cond.getBody());
                      // builder.create<mlir::fmi3::EquationCallOp>(modelOp.getLoc(), eqOp.getCallee(), eqIndices);
                      createEquationCallOp(builder, eqOp, eqOp.getIndices(), fmi3IC, modelOp, varInitialDeps);
                      if(var.indices == varInitialDeps.getVarIndices()){
                        varInitialDeps.erase();
                        it = initialDeps.erase(it);
                      } else {
                        varInitialDeps.setVarIndices(varInitialDeps.getVarIndices() - var.indices);
                        ++it;
                      }
                      break;
                    } else { 

                      IndexSet interestedIndices = varInitialDeps.getVarIndices().intersect(var.indices);
                      
                      llvm::errs() << "IN ELSE\n";
                      // check if intersection not empty
                      if(!interestedIndices.empty()){// TODO : another possible case when vrUpdateOp have var indices containing only part of indices of the written var (not considered using array dep)
                        builder.setInsertionPointToEnd(fmi3IC.getBody());

                        IndexSet eqIndices = findEquationIndices(eqOp.getIndices(), var.indices, interestedIndices);

                        createEquationCallOp(builder, eqOp, eqIndices, fmi3IC, modelOp, varInitialDeps);

                        if(var.indices.contains(varInitialDeps.getVarIndices())){
                          llvm::errs() << "var.indices " << var.indices << " CONTAINS varInitialDeps.getVarIndices() " << varInitialDeps.getVarIndices() <<"\n";
                          varInitialDeps.erase();
                          it = initialDeps.erase(it);
                        }else {
                          llvm::errs() << "var.indices " << var.indices << " NOT CONTAINS varInitialDeps.getVarIndices() " << varInitialDeps.getVarIndices() <<"\n";
                          varInitialDeps.setVarIndices(varInitialDeps.getVarIndices() - interestedIndices);
                          ++it;
                        }
                        break;
                      }
                      
                    }
                  } 
                  ++it;
                
                }else if(auto callOp = mlir::dyn_cast<CallOp>(op)){
                  if(varInitialDeps.getVarName() == var.name.getRootReference() && var.indices.contains(varInitialDeps.getVarIndices())){
                    llvm::errs() << "FOUND MATCH VAR " << varInitialDeps.getVarName() << varInitialDeps.getVarIndices() << "\n";
                    foundVar.indices += varInitialDeps.getVarIndices();
                    if(!found){
                      builder.setInsertionPointToEnd(fmi3IC.getBody());
                      // create condition op and its blockRegion
                      auto cond = builder.create<mlir::fmi3::UpdateConditionOp>(modelOp.getLoc(), varInitialDeps.getDeps());
                      mlir::OpBuilder::InsertionGuard guard(builder);
                      builder.createBlock(&cond.getBodyRegion());
                      builder.setInsertionPointToEnd(cond.getBody());
                      builder.clone(*callOp);
                      found = true;

                    }
                    
                    varInitialDeps.erase();
                    it = initialDeps.erase(it);
                    // all indices found
                    if(var.indices == foundVar.indices){
                      break;
                    }
                  } else {
                    ++it;
                  }
                  
                }
              }
            }
          }
          
            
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

void UpdateFMI3InfoPass::createEquationCallOp(mlir::OpBuilder &builder, EquationCallOp eqOp, IndexSet eqIndices,
  mlir::fmi3::UpdateICOp fmi3IC, ModelOp modelOp, mlir::fmi3::VariableInitialDepOp varInitialDeps){
  builder.setInsertionPointToEnd(fmi3IC.getBody());
  // create condition op and its blockRegion
  auto cond = builder.create<mlir::fmi3::UpdateConditionOp>(modelOp.getLoc(), varInitialDeps.getDeps());
  mlir::OpBuilder::InsertionGuard guard(builder);
  builder.createBlock(&cond.getBodyRegion());
  builder.setInsertionPointToEnd(cond.getBody());
  builder.create<mlir::fmi3::EquationCallOp>(modelOp.getLoc(), eqOp.getCallee(), eqIndices);
}


namespace mlir::bmodelica {

std::unique_ptr<mlir::Pass> createUpdateFMI3InfoPass() {
  return std::make_unique<UpdateFMI3InfoPass>();
}  
} // namespace mlir::bmodelica