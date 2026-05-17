#define DEBUG_TYPE "generate-fmu-xml"

#include "marco/Dialect/BaseModelica/Transforms/GenerateFMUXML.h"
#include "marco/Dialect/BaseModelica/IR/Dialect.h"
#include "llvm/Support/Debug.h"
#include "llvm/Support/Chrono.h"
#include "llvm/Support/FormatVariadic.h"
#include "llvm/ADT/TypeSwitch.h"
#include "llvm/ADT/SetVector.h"

#include <random>


namespace mlir::bmodelica {
#define GEN_PASS_DEF_GENERATEFMUXMLPASS
#include "marco/Dialect/BaseModelica/Transforms/Passes.h.inc"
} // namespace mlir::bmodelica

using namespace ::mlir::bmodelica;

namespace{
// store info for FMI
struct FMUInfo {
  std::string instanceToken;
  llvm::StringMap<int> valueReferences;
  llvm::StringMap<llvm::StringRef> derivatives;
  llvm::SmallVector<std::string> outputs;
  llvm::SmallVector<std::string> unknowns;
  llvm::StringMap<llvm::SmallVector<std::string>> dependencies;
};
}

namespace {
class XmlBuilder {
  llvm::raw_ostream &os;
public:
  XmlBuilder(llvm::raw_ostream &os) : os(os){}

  void addHeader(){
    os << "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n";
  }

  void printAttrs(llvm::SmallVector<std::pair<llvm::StringRef, std::string>> attrs){
    for(auto attr : attrs){
      if(!attr.second.empty()){
        os << " " << attr.first << "=\"" << attr.second << "\"";
      } 
    }
  }

  void openTag(llvm::StringRef tagName, llvm::SmallVector<std::pair<llvm::StringRef, std::string>> attrs, int level) {
    os.indent(level*2);
    os << "<" << tagName;
    printAttrs(attrs);
    os << ">\n";
  }

  void closeTag(llvm::StringRef tagName, int level) {
    os.indent(level*2);
    os << "</" << tagName << ">\n";
  }
  
  void addInlineTag(llvm::StringRef tagName, llvm::SmallVector<std::pair<llvm::StringRef, std::string>> attrs){
    os << "<" << tagName;
    printAttrs(attrs);
    os << "/>\n";    
  }

  void addTag(llvm::StringRef tagName, llvm::SmallVector<std::pair<llvm::StringRef, std::string>> attrs, 
  llvm::SmallVector<std::pair<llvm::StringRef, llvm::SmallVector<std::pair<llvm::StringRef, std::string>>>>children,
  int level
  ){
    os.indent(level*2);
    if(!children.size()){
      addInlineTag(tagName, attrs);
    }else{
      os << "<" << tagName;
      printAttrs(attrs);
      os << ">\n";
      for(auto child : children){
        os.indent((level+1)*2);
        addInlineTag(child.first, child.second);
      }
      os.indent(level*2);
      os << "</" << tagName << ">\n";
    }
  }

  std::string getTime(){
    llvm::sys::TimePoint<> time = std::chrono::system_clock::now();
    std::string date = llvm::formatv("{0:%Y-%m-%dT%H:%M:%SZ}", time).str();
    return date;
  }
};
}

namespace {
class GenerateFMUXMLPass
    : public mlir::bmodelica::impl::GenerateFMUXMLPassBase<GenerateFMUXMLPass> {
      std::shared_ptr<llvm::raw_ostream> ostream;
      llvm::StringMap<StartOp> startOps;
      FMUInfo info;
      
public:
  using GenerateFMUXMLPassBase<GenerateFMUXMLPass>::GenerateFMUXMLPassBase; 
  GenerateFMUXMLPass() {}
  
  explicit GenerateFMUXMLPass(std::shared_ptr<llvm::raw_ostream> os) : ostream(os) {}

  void runOnOperation() override;

private:
  mlir::LogicalResult processModelOp(ModelOp modelOp);
  void generateStartMap(ModelOp modelOp);
  void generateFMUInfo(ModelOp modelOp); // TODO InstanceToken must be stored for FMI
  std::string generateInstanceToken(llvm::StringRef modelName);
  void generateDependenciesMap(ModelOp modelOp);

  void emitXML(ModelOp modelOp);
  std::string getType(VariableOp var);
  std::string getCausality(VariableOp var);
  std::string getVariability(VariableOp var);
  std::string getStartValue(VariableOp var);
  llvm::SmallVector<std::pair<llvm::StringRef, llvm::SmallVector<std::pair<llvm::StringRef, std::string>>>> getDimensions(VariableOp var);
  llvm::SmallVector<unsigned> getDependencies (llvm::StringRef var);
  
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
  generateStartMap(modelOp);
  generateFMUInfo(modelOp);
  emitXML(modelOp);   
  return mlir::success();        
}
        
void GenerateFMUXMLPass::generateStartMap(ModelOp modelOp) {
  for (StartOp startOp : modelOp.getOps<StartOp>()) {
    assert(startOp.getVariable().getNestedReferences().empty());
    startOps[startOp.getVariable().getRootReference()] = startOp;
  }
}

void GenerateFMUXMLPass::generateFMUInfo(ModelOp modelOp) {
  llvm::SmallVector<VariableOp> vars;
  modelOp.collectVariables(vars);
  
  // assign for each variable a valueReference
  int i = 0;
  for(auto var: vars){
    info.valueReferences[var.getSymName()] = i++;
  }
  // map the derivatives to derived variable
  for(auto der : modelOp.getDerivativesMap().getDerivedVariables()){
    info.derivatives[modelOp.getDerivativesMap().getDerivative(der).value().getRootReference()] = der.getRootReference();
  }
  // generate a instanceToken
  info.instanceToken = generateInstanceToken(modelOp.getSymName());

}

std::string GenerateFMUXMLPass:: generateInstanceToken(llvm::StringRef modelName){
    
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

void GenerateFMUXMLPass::generateDependenciesMap(ModelOp modelOp){
  llvm::SmallVector<EquationInstanceOp> initialEqs;
  modelOp.collectInitialEquations(initialEqs);

  for(auto unknown : info.unknowns){
    llvm::errs() << "Enter For " << unknown << "\n";
    for(auto initialEq : initialEqs){
      if(initialEq.getMatch().name.getRootReference() == unknown){
        
        for(auto varGet : initialEq.getTemplate().getOps<VariableGetOp>()){
          varGet.dump();
          // add variables which get is present in the initial eq
          if(varGet.getVariable() != unknown){
            info.dependencies[unknown].push_back(varGet.getVariable().str());
          }
        }
          
        
      }
    }
    llvm::errs() << "Size For " << unknown << " = " << info.dependencies[unknown].size() << "\n";
  }
}

void GenerateFMUXMLPass::emitXML(ModelOp modelOp) {

  llvm::ArrayRef<llvm::StringRef> attrs;
  llvm::SmallVector<VariableOp> vars;
  llvm::SmallVector<EquationInstanceOp> initialEquations;
  llvm::SmallVector<EquationInstanceOp> dynamicEquations;
  llvm::SmallVector<SCCOp> initialSCCs;
  attrs = modelOp.getAttributeNames();
  for(auto attr : attrs){
    llvm::errs() << attr << " " << modelOp.getSymNameAttr() << " "<< modelOp.getSymNameAttr().getValue() << " " << modelOp.getSymName();
  }
  llvm::errs() << "\n";
  modelOp.collectVariables(vars);
  modelOp.collectInitialEquations(initialEquations);
  modelOp.collectMainEquations(dynamicEquations);

  XmlBuilder xml(ostream? *ostream : llvm::outs());
  xml.addHeader();
  // open the main tag
  xml.openTag("fmiModelDescription", 
    //attrs
    {{"fmiVersion", "3"}, {"modelName", modelOp.getName().str()}, 
    {"instanceToken", info.instanceToken}, 
    {"generationTool", "MARCO"}, {"generationDateAndTime", xml.getTime()},
    {"variableNamingConvention", "structured"}}, 
    //tag level
    0);  
  // add <CoSimulation>
  xml.addTag("CoSimulation", 
    {{"modelIdentifier", modelOp.getSymName().str()}, 
    {"canHandleVariableCommunicationStepSize", "true"}
    }, {}, 1);

  // open <ModelVariables>
  xml.openTag("ModelVariables", {}, 1);
  for(auto var : vars){
    xml.addTag(getType(var), {
      {"name", var.getSymName().str()}, {"valueReference", std::to_string(info.valueReferences[var.getSymName()])},
      {"causality", getCausality(var)}, {"variability", getVariability(var)},
      {"start", getStartValue(var)} 
    }, {getDimensions(var)}, 2);
  }
  xml.closeTag("ModelVariables", 1);
  
  // find dependencies to all unknown vars
  generateDependenciesMap(modelOp);


  // open <ModelStructure>
  xml.openTag("ModelStructure", {}, 1);
  for(auto output : info.outputs){
    xml.addTag("Output", {{"valueReference", std::to_string(info.valueReferences[output])}}, {}, 2);
  }
  for(auto var : vars){
    llvm::StringRef name = var.getSymName();
    if(info.derivatives.contains(name)){
      xml.addTag("ContinuousStateDerivative", {
        {"valueReference", std::to_string(info.valueReferences[name])},
        {"dependencies", std::to_string(info.valueReferences[info.derivatives[name]])},
        {"dependenciesKind", "dependent"}
      }, {}, 2);
    }
  }
  auto getString = [](llvm::SmallVector<unsigned> vec){
    std::string result;
    for(auto v : vec){
      result.append(llvm::formatv(" {0}", v));
    }
    return result.substr(1);
  };
  for(auto unknown : info.unknowns){
    xml.addTag("InitialUnknown", {
      {"valueReference", std::to_string(info.valueReferences[unknown])},
      {"dependencies", getString(getDependencies(unknown))}    
  }, {}, 2);
  }
  

  // close
  xml.closeTag("fmiModelDescription", 0);
}

std::string GenerateFMUXMLPass::getType(VariableOp var){
  return llvm::TypeSwitch<mlir::Type, std::string>(
      var.getVariableType().getElementType()
    ).Case<RealType>([](auto t){return "Float64";})
    .Case<IntegerType>([](auto t){return "Int32";})
    .Case<BooleanType>([](auto t){return "Boolean";})
    .Default([&](auto t){ 
      var.getVariableType().getElementType().dump(); 
      return "Else";});
}

std::string GenerateFMUXMLPass::getCausality(VariableOp var){
  if(var.isParameter()){
      return "parameter";
    }
    if(var.isInput()){
      return "input";
    }
    if(var.isOutput()){
      info.outputs.push_back(var.getSymName().str());
      return "output";
    }
    return "";
}

std::string GenerateFMUXMLPass::getVariability(VariableOp var){
  if(var.isConstant()){
      return "constant";
    }else if(var.isDiscrete()){
      return "discrete";
    }else{
      if(auto startOp = startOps[var.getSymName()]){
        if(startOp.getFixed()){
          return "fixed";
        }
      }
      return "";
    }
}

std::string GenerateFMUXMLPass::getStartValue(VariableOp var){
  if(auto startOp = startOps[var.getSymName()]){
    if(!startOp.getImplicit()){
      mlir::Block &block = startOp.getBodyRegion().front();
      // check first Operand of the last YieldOp (if ConstantOp OK)
      auto op = mlir::dyn_cast<YieldOp>(block.getTerminator());
      // add start attr only if constant type
      if(auto c = op.getOperand(0).getDefiningOp<ConstantOp>()){ 
        auto valueAttr = c.getValue();
        return llvm::TypeSwitch<mlir::Type, std::string>(valueAttr.getType())
          .Case<RealType>([&](auto t){
              auto value = mlir::dyn_cast<RealAttr>(valueAttr).getValue();
              return llvm::formatv("{0}", value.convertToDouble()).str();
            })
          .Case<IntegerType>([&](auto t){
              auto value = mlir::dyn_cast<IntegerAttr>(valueAttr).getValue();
              return std::to_string(value.getSExtValue());
            })
          .Case<BooleanType>([&](auto t){
              auto value = mlir::dyn_cast<BooleanAttr>(valueAttr).getValue();
              return value? "true":"false";
            })
          .Case<mlir::TensorType>([&](auto t){
              std::string result = "";
              if(auto valuesAttr = mlir::dyn_cast<DenseRealElementsAttr>(valueAttr)){
                for(auto v : valuesAttr.getValues()){
                  result.append(llvm::formatv(" {0}", v.convertToDouble()).str());
                }
                result = result.substr(1);
              }
              if(auto valuesAttr = mlir::dyn_cast<DenseIntegerElementsAttr>(valueAttr)){
                for(auto v : valuesAttr.getValues()){
                  result.append(llvm::formatv(" {0}", v).str());
                }
                result = result.substr(1);
              }
              if(auto valuesAttr = mlir::dyn_cast<DenseBooleanElementsAttr>(valueAttr)){
                for(auto v : valuesAttr.getValues()){
                  result.append(llvm::formatv(" {0}", v?"true":"false").str());
                }
                result = result.substr(1);
              }
              
              return result;
            })
          .Default([&](auto t){
              valueAttr.getType().dump();
              return "";
            });
      }
    }
  }
  // add variables without start value in unknows
  info.unknowns.push_back(var.getSymName().str());
  return "";
}

llvm::SmallVector<std::pair<llvm::StringRef, llvm::SmallVector<std::pair<llvm::StringRef, std::string>>>> 
  GenerateFMUXMLPass::getDimensions(VariableOp var){
  llvm::SmallVector<std::pair<llvm::StringRef, llvm::SmallVector<std::pair<llvm::StringRef, std::string>>>> dimensions; 
  
  for(auto v : var.getVariableType().getShape()){
    dimensions.push_back({"Dimension", {{"start", std::to_string(v)}}});
  }
  return dimensions;
}

llvm::SmallVector<unsigned> GenerateFMUXMLPass::getDependencies(llvm::StringRef var){
  llvm::SmallSetVector<unsigned, 1> dependencies;
  auto deps = info.dependencies[var];
  if(!deps.empty()){
    for(auto dep : deps){
      if(!info.dependencies.contains(dep)){
        //dependencies.push_back(info.valueReferences[dep]);
        dependencies.insert(info.valueReferences[dep]);
      }else{
        //dependencies.append(getDependencies(dep));
        auto parentDep = getDependencies(dep);
        dependencies.insert(parentDep.begin(), parentDep.end());
      }
    }
  }
  //llvm::sort(dependencies);
  //dependencies.erase(std::unique(dependencies.begin(), dependencies.end()), dependencies.end());
  return dependencies.takeVector();
}

namespace mlir::bmodelica {

std::unique_ptr<mlir::Pass> createGenerateFMUXMLPass() {
  return std::make_unique<GenerateFMUXMLPass>();
}  

std::unique_ptr<mlir::Pass> createGenerateFMUXMLPass(std::shared_ptr<llvm::raw_ostream> os) {
  return std::make_unique<GenerateFMUXMLPass>(os);
}
} // namespace mlir::bmodelica