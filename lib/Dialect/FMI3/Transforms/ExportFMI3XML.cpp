#define DEBUG_TYPE "export-fmi3-xml"

#include "marco/Dialect/FMI3/Transforms/ExportFMI3XML.h"
#include "marco/Dialect/FMI3/IR/Dialect.h"
#include "llvm/Support/Debug.h"
#include "llvm/Support/FormatVariadic.h"
#include "llvm/ADT/TypeSwitch.h"

#include <random>


namespace mlir::fmi3 {
#define GEN_PASS_DEF_EXPORTFMI3XMLPASS
#include "marco/Dialect/FMI3/Transforms/Passes.h.inc"
} // namespace mlir::fmi3

using namespace ::mlir::fmi3;

namespace {
class XmlBuilder {
  llvm::raw_ostream &os;
  unsigned int level=0;
  llvm::SmallVector<llvm::StringRef> openTags;
public:
  XmlBuilder(llvm::raw_ostream &os) : os(os){}

  void addHeader(){
    os << "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n";
  }

  template <typename T>
  void printAttr(llvm::StringRef attrName, const T &attrValue){
    if(!llvm::formatv("{0}", attrValue).str().empty()){
      os << " " << attrName << "=\"" << attrValue << "\"";
    }
  }

  template <typename T>
  void printAttrVec(llvm::StringRef attrName, llvm::ArrayRef<T> attrValues){
    os << " " << attrName << "=\"";
    if(!attrValues.empty()){
      os << llvm::formatv("{0:$[ ]}", llvm::make_range(attrValues.begin(), attrValues.end()));
    }
    os << "\"";
  }

  void printStartAttr(llvm::StringRef attrName, mlir::Attribute startAttr){
    llvm::TypeSwitch<mlir::Attribute>(startAttr)
        .Case<mlir::FloatAttr>([&](mlir::FloatAttr attr){
          printAttrVec<llvm::APFloat>(attrName, {attr.getValue()});
        })
        .Case<mlir::BoolAttr>([&](mlir::BoolAttr attr){
          printAttrVec<bool>(attrName, {attr.getValue()});
        })
        .Case<mlir::IntegerAttr>([&](mlir::IntegerAttr attr){
          printAttrVec<llvm::APInt>(attrName, {attr.getValue()});
        })
        .Case<mlir::ArrayAttr>([&](mlir::ArrayAttr attrs){
          llvm::SmallVector<bool> values = llvm::to_vector(attrs.getAsValueRange<mlir::BoolAttr>());
          printAttrVec<bool>(attrName, values);
        })
        .Case<mlir::DenseElementsAttr>([&](mlir::DenseElementsAttr attrs) {
          if(attrs.getElementType().isFloat()){
            llvm::SmallVector<llvm::APFloat> values = llvm::to_vector(attrs.getValues<llvm::APFloat>());
            printAttrVec<llvm::APFloat>(attrName, values);
          }else if(attrs.getElementType().isInteger()){
            llvm::SmallVector<llvm::APInt> values = llvm::to_vector(attrs.getValues<llvm::APInt>());
            printAttrVec<llvm::APInt>(attrName, values);
          }
        })
        ;
  }

  template<typename T>
  void printAttrs(llvm::ArrayRef<std::pair<llvm::StringRef, T>> attrs){
    for(auto attr : attrs){
       printAttr(attr.first, attr.second);
    }
  }

  template<typename T = std::string>
  void openTag(llvm::StringRef tagName, llvm::ArrayRef<std::pair<llvm::StringRef, T>> attrs, bool end = true) {
    os.indent(level++*2);
    os << "<" << tagName;
    printAttrs(attrs);

    if(end){
      os << ">\n";
      openTags.push_back(tagName);
    }else{
      openTags.push_back(tagName);
      openTags.push_back(">");
    }
  }

  void closeTag(bool inlineTag=false, bool all=false) {
    if(!openTags.empty()){
      if(openTags.back()==">"){
        if(inlineTag){
          os << "/";
          openTags.pop_back(); // extra pop for tag name stored at addTag timeù
          level--;
        }
        os << ">\n";
        openTags.pop_back(); 
      }else{
        os.indent(--level*2);
        os << "</" << openTags.back() << ">\n";
        openTags.pop_back();
      }
      if(all){
        closeTag(false, true);
      }
    }
  }
  
  template<typename T = std::string>
  void addInlineTag(llvm::StringRef tagName, llvm::ArrayRef<std::pair<llvm::StringRef, T>> attrs){
    os << "<" << tagName;
    printAttrs(attrs);
    os << "/>\n";    
  }

  template<typename T = std::string>
  void addTag(llvm::StringRef tagName, llvm::ArrayRef<std::pair<llvm::StringRef, T>> attrs, 
  llvm::ArrayRef<std::pair<llvm::StringRef, llvm::ArrayRef<std::pair<llvm::StringRef, std::string>>>> children = {}){
    os.indent(level*2);
    if(!children.size()){
      addInlineTag(tagName, attrs);
    }else{
      os << "<" << tagName;
      printAttrs<T>(attrs);
      os << ">\n";
      for(auto child : children){
        os.indent((level+1)*2);
        addInlineTag(child.first, child.second);
      }
      os.indent(level*2);
      os << "</" << tagName << ">\n";
    }
      
  }
};
}



namespace {
class ExportFMI3XMLPass
    : public mlir::fmi3::impl::ExportFMI3XMLPassBase<ExportFMI3XMLPass> {
      std::shared_ptr<llvm::raw_ostream> ostream;
      
public:
  using ExportFMI3XMLPassBase<ExportFMI3XMLPass>::ExportFMI3XMLPassBase; 
  ExportFMI3XMLPass() {}
  
  explicit ExportFMI3XMLPass(std::shared_ptr<llvm::raw_ostream> os) : ostream(os) {}

  void runOnOperation() override;

private:
  std::string getType(mlir::Type varType);
  template <typename T>
  void eraseOp(mlir::ArrayRef<T> opArray);
};
} // namespace

void ExportFMI3XMLPass::runOnOperation() {
  auto moduleOp = getOperation();
  mlir::OpBuilder builder(moduleOp);
  XmlBuilder xml(ostream? *ostream : llvm::outs());

  xml.addHeader();

  // addModelDescriptionSection
  llvm::SmallVector<ModelNameOp,1> name;
  llvm::SmallVector<InstantiationTokenOp, 1> instantiationToken;
  llvm::SmallVector<ModelDescOp, 1> modelDesc;
  moduleOp->walk([&](ModelNameOp op){
    name.push_back(op);
  });
  moduleOp->walk([&](InstantiationTokenOp op){
    instantiationToken.push_back(op);
  });
  moduleOp->walk([&](ModelDescOp op){
    modelDesc.push_back(op);
  });
  xml.openTag<llvm::StringRef>("fmiModelDescription", 
    {{"fmiVersion", modelDesc.front().getFmiVersion()}, {"modelName", name.front().getModelName()}, 
    {"instantiationToken", instantiationToken.front().getInstantiationToken()}, 
    {"generationTool", modelDesc.front().getGenerationTool()}, {"generationDateAndTime", modelDesc.front().getGenerationDateAndTime()},
    {"variableNamingConvention", modelDesc.front().getNamingConvention()}});
  
  eraseOp<ModelNameOp>(name);
  eraseOp<ModelDescOp>(modelDesc);

  // addCoSimulation  
  if(modelDesc.front().getIsCoSimulation()){
    llvm::SmallVector<CosimulationOp,1> cosim;
    moduleOp->walk([&](CosimulationOp op){
      cosim.push_back(op);
    });
    xml.openTag<llvm::StringRef>("CoSimulation",
    // CoSimulation attrs 
    {{"modelIdentifier", cosim.front().getModelIdentifier()}, 
    {"maxOutputDerivativeOrder", std::to_string(cosim.front().getMaxOutputDerivativeOrder())}
    }, false);
    for(auto attr: cosim.front()->getAttrs()){
      if(auto boolAttr = mlir::dyn_cast<mlir::BoolAttr>(attr.getValue())){
        xml.printAttr(attr.getName(), boolAttr);
      }
    }
    xml.closeTag(true);
    eraseOp<CosimulationOp>(cosim);
  }
  
  // addDefaultExperiment
  llvm::SmallVector<StartTimeOp,1> startTime;
  llvm::SmallVector<EndTimeOp, 1> endTime;
  moduleOp->walk([&](StartTimeOp op){
    startTime.push_back(op);
  });
  moduleOp->walk([&](EndTimeOp op){
    endTime.push_back(op);
  });
  auto startT = startTime.front().getStartTime().has_value()?startTime.front().getStartTime().value().convertToDouble():0;
  auto endT = endTime.front().getEndTime().has_value()?endTime.front().getEndTime().value().convertToDouble():10;

  xml.addTag<float>("DefaultExperiment",
    {{"startTime", startT}, 
    {"stopTime", endT}
    });

  eraseOp<StartTimeOp>(startTime);
  eraseOp<EndTimeOp>(endTime);

  // addModelVariables
  llvm::SmallVector<VariableOp> variables;
  llvm::DenseMap<int32_t, StartOp> starts;
  llvm::DenseMap<int32_t, DerivativeOp> derivatives;
  llvm::SmallVector<int32_t, 1> algebraics;
  // Collect all the VariableOp and StartOp
  moduleOp->walk([&](VariableOp varOp) {
    variables.push_back(varOp);
  });

  // Collect all the StartOp and store the vrs
  llvm::SmallVector<int32_t> start_vrs;
  moduleOp->walk([&](StartOp op) {
    starts[op.getValueReference()] = op;
    start_vrs.push_back(op.getValueReference());
  });
  moduleOp->walk([&](DerivativeOp op) {
    derivatives[op.getValueReference()] = op;
  });
  xml.openTag("ModelVariables", {});
  for(auto var : variables){
    xml.openTag<llvm::StringRef>(getType(var.getType()), {{"name", var.getName()}}, false);
    xml.printAttr("valueReference", var.getValueReference());
    if(var.getCausality() != Causality::Local){
      xml.printAttr("causality", var.getCausality());
    }
    if(var.getVariability() != Variability::Continuous){
      xml.printAttr("variability", var.getVariability());
    }
    if(var.getIsExactInitial() &&  var.getVariability()!=Variability::Constant && (var.getCausality()==Causality::Local || var.getCausality()==Causality::Output)){
      xml.printAttr("initial", "exact");
    }
    if(auto start = starts.lookup(var.getValueReference())){
      xml.printStartAttr("start", start.getStartValue().value());
    }
    if(auto derivative = derivatives.lookup(var.getValueReference())){
      xml.printAttr("derivative", derivative.getDerivedVr());
    }
    xml.closeTag(var.getDimensions().empty());
    for(auto dim : var.getDimensions()){
      xml.addTag<int>("Dimension", {{"start", mlir::dyn_cast<mlir::IntegerAttr>(dim).getInt()}});
    }
    if(!var.getDimensions().empty()){
      xml.closeTag();
    }
    if(var.getIsAlgebraic() && var.getCausality() == Causality::Local){ /* For Model Structure */
      algebraics.push_back(var.getValueReference());
    }
  }
  xml.closeTag();
  
  // addModelStructure
  llvm::SmallVector<OutputListOp> outputs;
  llvm::SmallVector<InitialUnknownOp> unknowns;
  llvm::DenseMap<int32_t, DynamicDepOp> dynamicDeps;
  llvm::DenseMap<int32_t, InitialDepOp> initialDeps;
  
  moduleOp->walk([&](OutputListOp op) {
    outputs.push_back(op);
  });
  moduleOp->walk([&](InitialUnknownOp op) {
    unknowns.push_back(op);
  });
  moduleOp->walk([&](DynamicDepOp op) {
    dynamicDeps[op.getValueReference()] = op;
  });
  moduleOp->walk([&](InitialDepOp op) {
    initialDeps[op.getValueReference()] = op;
  });

  xml.openTag("ModelStructure", {});

  auto printMSTags = [&] (llvm::StringRef tagName, int valueReference, mlir::ArrayAttr depsAttr){
    xml.openTag<unsigned int>(tagName, {
    {"valueReference", valueReference}}, false);
    auto deps = llvm::to_vector(depsAttr.getAsValueRange<mlir::IntegerAttr>());
    xml.printAttrVec<llvm::APInt>("dependencies", deps);
    llvm::SmallVector<std::string> depKinds(deps.size(), "dependent");
    xml.printAttrVec<std::string>("dependenciesKind", depKinds);
    xml.closeTag(true);
  };
  if(!outputs.empty()){
    for(auto output : outputs.front().getOutputs()) {
      auto vr = mlir::dyn_cast<mlir::IntegerAttr>(output).getInt();
      printMSTags("Output", vr, dynamicDeps.lookup(vr).getDynamicDeps());
    }
  }
  for(auto derivative : derivatives.values()) {
    auto vr = derivative.getValueReference();
    printMSTags("ContinuousStateDerivative", vr, dynamicDeps.lookup(vr).getDynamicDeps());
  }
  /* Filter the algebraics */
  if(!unknowns.empty()){

    for(auto unknown : unknowns.front().getUnknowns()) {
      auto vr = mlir::dyn_cast<mlir::IntegerAttr>(unknown).getInt();
      bool isAlgebraic = false;
      for(auto a : algebraics){
        if(a == vr){
          isAlgebraic = true;
          break;
        }
      }
      if(!isAlgebraic){
        printMSTags("InitialUnknown", vr, initialDeps.lookup(vr).getInitialDeps());
      }  
    }
  }
  xml.closeTag(false, true);

  eraseOp<StartOp>(llvm::to_vector(starts.values()));
  eraseOp<DerivativeOp>(llvm::to_vector(derivatives.values()));
  eraseOp<OutputListOp>(outputs);
  eraseOp<InitialUnknownOp>(unknowns);
  eraseOp<DynamicDepOp>(llvm::to_vector(dynamicDeps.values()));
  eraseOp<InitialDepOp>(llvm::to_vector(initialDeps.values()));

  // Create startsOp
  builder.setInsertionPointToEnd(moduleOp.getBody());
  builder.create<mlir::fmi3::StartsOp>(moduleOp.getLoc(), builder.getI32ArrayAttr(start_vrs));
}

// Get directly the bit-width of the type stored in the varOp 
std::string ExportFMI3XMLPass::getType(mlir::Type varType){
  if(mlir::isa<mlir::FloatType>(varType)){

    return "Float"+std::to_string(varType.getIntOrFloatBitWidth());
  }
  if(mlir::isa<mlir::IntegerType>(varType)){
    if(auto intType = mlir::dyn_cast<mlir::IntegerType>(varType)){
      if (intType.getWidth() == 1) {
        return "Boolean";
      }
    }
    return "Int"+std::to_string(varType.getIntOrFloatBitWidth());
  }
  return "Else";
}
template<typename T>
void ExportFMI3XMLPass::eraseOp(mlir::ArrayRef<T> opArray){
  for(auto op : opArray){
    op.erase();
  }
}


namespace mlir::fmi3 {

std::unique_ptr<mlir::Pass> createExportFMI3XMLPass() {
  return std::make_unique<ExportFMI3XMLPass>();
}  

std::unique_ptr<mlir::Pass> createExportFMI3XMLPass(std::shared_ptr<llvm::raw_ostream> os) {
  return std::make_unique<ExportFMI3XMLPass>(os);
}
} // namespace mlir::fmi3