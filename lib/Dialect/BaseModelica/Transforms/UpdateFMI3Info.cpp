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
  // Model Deps for unknown var
  llvm::SmallVector<InitialOp> initials;

  mlir::SymbolTableCollection symbolTableCollection;

  ScheduleOp ic;
  // Lookup the IC model
  ic = symbolTableCollection.getSymbolTable(modelOp).lookup<ScheduleOp>("ic");
  if(ic){
    // Map the variable name to the equationName, variableIndices, equationIndices
    llvm::StringMap<llvm::SmallVector<std::pair<std::pair<mlir::StringRef, IndexSet>, IndexSet>>> startEqs;

    // create the map
    ic.walk([&](InitialOp initial){
      initial.walk([&](ScheduleBlockOp op){
        for(auto var : op.getWrittenVariables()){
          op.walk([&](EquationCallOp eq){
            startEqs[var.name.getRootReference()].push_back({{eq.getCallee(), eq.getIndices()}, var.indices});
          }); 
        }
      });
    });
    
    // update the EquationCallOps in InitialDependentComputationOps
    moduleOp.walk([&](mlir::fmi3::InitialDependentComputationOp initialDep){
      initialDep.walk([&](mlir::fmi3::EquationCallOp callOp){
        for(auto startEq: startEqs.lookup(callOp.getValue())){
          if(callOp.getIndices() == startEq.second){ // check variable indices
            callOp.setValue(startEq.first.first);  // set equationName
            callOp.setIndices(startEq.first.second); // set equation indices
            break;
          }
        }
      });
    });
  
  }
  
  return mlir::success();
}

namespace mlir::bmodelica {

std::unique_ptr<mlir::Pass> createUpdateFMI3InfoPass() {
  return std::make_unique<UpdateFMI3InfoPass>();
}  
} // namespace mlir::bmodelica