#define DEBUG_TYPE "generate-fmu-xml"

#include "marco/Dialect/BaseModelica/Transforms/GenerateFMUXML.h"
#include "marco/Dialect/BaseModelica/IR/Dialect.h"
#include "llvm/Support/Debug.h"

namespace mlir::bmodelica {
#define GEN_PASS_DEF_GENERATEFMUXMLPASS
#include "marco/Dialect/BaseModelica/Transforms/Passes.h.inc"
} // namespace mlir::bmodelica

using namespace ::mlir::bmodelica;

namespace {
class XmlBuilder {
  llvm::raw_ostream &os;
public:
  XmlBuilder(llvm::raw_ostream &os) : os(os){}

  void addHeader(){
    os << "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n";
  }
  
  void addInlineTag(llvm::StringRef tagName, std::initializer_list<std::pair<llvm::StringRef, llvm::StringRef>> attrs){
    os << "<" << tagName;
    for(auto attr : attrs){
      os << " " << attr.first << "=" << attr.second;
    }
    os << "/>\n";    
  }

  void addTag(llvm::StringRef tagName, std::initializer_list<std::pair<llvm::StringRef, llvm::StringRef>> attrs, 
  std::initializer_list<std::pair<llvm::StringRef, std::initializer_list<std::pair<llvm::StringRef, llvm::StringRef>>>>children){
    os << "<" << tagName;
    for(auto attr : attrs){
      os << " " << attr.first << "=" << attr.second;
    }
    os << ">\n";
    for(auto child : children){
      os << "  ";
      addInlineTag(child.first, child.second);
    }
    os << "<" << tagName << ">\n";
  }

};
}

namespace {
class GenerateFMUXMLPass
    : public mlir::bmodelica::impl::GenerateFMUXMLPassBase<GenerateFMUXMLPass> {
      std::shared_ptr<llvm::raw_ostream> ostream;
public:
  using GenerateFMUXMLPassBase<GenerateFMUXMLPass>::GenerateFMUXMLPassBase; 
  GenerateFMUXMLPass() {}
  
  explicit GenerateFMUXMLPass(std::shared_ptr<llvm::raw_ostream> os) : ostream(os) {}

  void runOnOperation() override;

private:
  mlir::LogicalResult processModelOp(ModelOp modelOp);
  void emitXML(ModelOp modelOp);
  int64_t getScalarEquationsCount(llvm::ArrayRef<EquationInstanceOp> equations);

};
} // namespace

void GenerateFMUXMLPass::runOnOperation() {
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

mlir::LogicalResult GenerateFMUXMLPass::processModelOp(ModelOp modelOp) {
  emitXML(modelOp);   
  return mlir::success();        
}
                                                

void GenerateFMUXMLPass::emitXML(ModelOp modelOp) {

  llvm::ArrayRef<llvm::StringRef> attrs;
  llvm::SmallVector<VariableOp> vars;
  llvm::SmallVector<EquationInstanceOp> initialEquations;
  llvm::SmallVector<EquationInstanceOp> dynamicEquations;
  attrs = modelOp.getAttributeNames();
  for(auto attr : attrs){
    llvm::errs() << attr << " " << modelOp.getSymNameAttr() << " "<< modelOp.getSymNameAttr().getValue() << " " << modelOp.getSymName();
  }
  llvm::errs() << "\n";
  modelOp.collectVariables(vars);
  modelOp.collectInitialEquations(initialEquations);
  modelOp.collectMainEquations(dynamicEquations);
  for(auto var : vars){
    llvm::errs() << var.getName() << " " << var.getSymName() << "\n";
  }

  int64_t numOfScalarInitialEquations =
      getScalarEquationsCount(initialEquations);

  int64_t numOfScalarDynamicEquations =
      getScalarEquationsCount(dynamicEquations);

  llvm::errs() << "# Initial equations: " << numOfScalarInitialEquations << "\n";
  llvm::errs() << "# Dynamic equations: " << numOfScalarDynamicEquations << "\n";

  XmlBuilder xml(ostream? *ostream : llvm::outs());
  xml.addHeader();
  xml.addInlineTag("fmiModelDescription", {{"fmiVersion", "3"}, {"modelName", modelOp.getName()}});
}

int64_t GenerateFMUXMLPass::getScalarEquationsCount(
    llvm::ArrayRef<EquationInstanceOp> equations) {
  int64_t result = 0;

  for (EquationInstanceOp equationOp : equations) {
    const IndexSet &indices = equationOp.getProperties().indices;

    if (!indices.empty()) {
      // Array equation.
      result += indices.size();
    } else {
      // Scalar equation.
      ++result;
    }
  }

  return result;
}




namespace mlir::bmodelica {

std::unique_ptr<mlir::Pass> createGenerateFMUXMLPass() {
  return std::make_unique<GenerateFMUXMLPass>();
}  

std::unique_ptr<mlir::Pass> createGenerateFMUXMLPass(std::shared_ptr<llvm::raw_ostream> os) {
  return std::make_unique<GenerateFMUXMLPass>(os);
}
} // namespace mlir::bmodelica