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

struct FMUVariable{
  unsigned valueReference;
  std::string type;
  llvm::StringRef derived;
  std::string causality;
  std::string variability;
  llvm::SmallVector<std::string> dependencies; 
  llvm::SmallVector<unsigned> initialDep;
  llvm::SmallVector<unsigned> dynamicDep;
  llvm::SmallVector<unsigned> dimensions;
  llvm::SmallVector<std::variant<bool, int64_t, double>> startValue;
};
// store info for FMI
struct FMUInfo {
  std::string modelName;
  std::string instanceToken;
  llvm::StringMap<FMUVariable> variables;
  //llvm::StringMap<int> valueReferences;
  //llvm::StringMap<std::string> type;
  //llvm::StringMap<llvm::StringRef> derivatives;
  llvm::SmallVector<std::string> outputs;
  llvm::SmallVector<std::string> unknowns;
  //llvm::StringMap<llvm::SmallVector<std::string>> dependencies;
};
}

namespace {
class XmlBuilder {
  llvm::raw_ostream &os;
  unsigned level=0;
  llvm::SmallVector<llvm::StringRef> openTags;
public:
  XmlBuilder(llvm::raw_ostream &os) : os(os){}

  void addHeader(){
    os << "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n";
  }

  template <typename T>
  void printAttr(llvm::StringRef attrName, T& attrValue){
    if(!llvm::formatv("{0}", attrValue).str().empty()){
      os << " " << attrName << "=\"" << attrValue << "\"";
    }
  }

  template <typename T>
  void printAttrVec(llvm::StringRef attrName, llvm::SmallVector<T> attrValues){
    if(!attrValues.empty()){
        os << " " << attrName << "=\"";
        unsigned i = 0;
        for(auto value : attrValues){
          os << value;
          if(++i == attrValues.size()){
            os << "\"";
          }else{
            os << " ";
          }
        }
    }
  }

  void printAttrVariant(llvm::StringRef attrName, llvm::SmallVector<std::variant<bool, int64_t, double>> attrValues){
    if(!attrValues.empty()){
      os << " " << attrName << "=\"";
      unsigned i = 0;
      for(auto value: attrValues){
        std::visit([&](auto&& arg) {
          os << llvm::formatv("{0}", arg);
        }, value);
        if(++i == attrValues.size()){
            os << "\"";
          }else{
            os << " ";
        }
      }
    }
  }

  template<typename T = std::string>
  void printAttrs(llvm::SmallVector<std::pair<llvm::StringRef, T>> attrs){
    for(auto attr : attrs){
       printAttr(attr.first, attr.second);
    }
  }

  template<typename T = std::string>
  void openTag(llvm::StringRef tagName, llvm::SmallVector<std::pair<llvm::StringRef, T>> attrs, bool end = true) {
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
  void addInlineTag(llvm::StringRef tagName, llvm::SmallVector<std::pair<llvm::StringRef, T>> attrs){
    os << "<" << tagName;
    printAttrs(attrs);
    os << "/>\n";    
  }

  template<typename T = std::string>
  void addTag(llvm::StringRef tagName, llvm::SmallVector<std::pair<llvm::StringRef, T>> attrs, 
  llvm::SmallVector<std::pair<llvm::StringRef, llvm::SmallVector<std::pair<llvm::StringRef, std::string>>>>children = {}){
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

  std::string getTime(){
    llvm::sys::TimePoint<> time = std::chrono::system_clock::now();
    std::string date = llvm::formatv("{0:%Y-%m-%dT%H:%M:%SZ}", time).str();
    return date;
  }

  void addModelDescriptionSection(FMUInfo info){
    openTag("fmiModelDescription", 
    //attrs
    {{"fmiVersion", "3"}, {"modelName", info.modelName}, 
    {"instanceToken", info.instanceToken}, 
    {"generationTool", "MARCO"}, {"generationDateAndTime", getTime()},
    {"variableNamingConvention", "structured"}});
  }

  void addCosimulationSection(FMUInfo info){
    addTag("CoSimulation",
    // CoSimulation attrs 
    {{"modelIdentifier", info.modelName}, 
    {"canHandleVariableCommunicationStepSize", "true"}
    }, {});
  }

  void addModelVariablesSection(FMUInfo info){
    openTag("ModelVariables", {});
    for(auto var : info.variables.keys()){
      FMUVariable variable = info.variables[var];
    
      openTag(variable.type, {{"name", var.str()}}, false);
      printAttr("valueReference", variable.valueReference);
      printAttrs({{"causality", variable.causality}, {"variability", variable.variability}});
      printAttrVariant("start", variable.startValue);
      if(!variable.derived.empty()){
        printAttr("derivative", info.variables[variable.derived].valueReference);
      }
      closeTag(variable.dimensions.size()==0);
      for(auto dim : variable.dimensions){
        addTag<unsigned>("Dimension", {{"start", dim}});
      }
      if(variable.dimensions.size()>0){
        closeTag();
      }
    }
    closeTag();
  }

  void addModelStructureSection(FMUInfo info){
    // open <ModelStructure>
    openTag("ModelStructure", {});
    for(auto output : info.outputs){
      addTag<unsigned>("Output", {{"valueReference", info.variables[output].valueReference}}, {});
    }
    for(auto var : info.variables.keys()){
      FMUVariable variable = info.variables[var];
      if(!variable.derived.empty()){
        openTag<unsigned>("ContinuousStateDerivative", {
          {"valueReference", variable.valueReference}}, false);
        printAttrVec("dependencies", variable.dynamicDep);
        llvm::SmallVector<std::string> depKinds(variable.dynamicDep.size(), "dependent");
        printAttrVec("dependenciesKind", depKinds);
        closeTag(true);
      }
    }
    for(auto unknown : info.unknowns){
      FMUVariable variable = info.variables[unknown];
      openTag<unsigned>("InitialUnknown", {
        {"valueReference", variable.valueReference}}, false);
      printAttrVec("dependencies", variable.initialDep);
      llvm::SmallVector<std::string> depKinds(variable.initialDep.size(), "dependent");
      printAttrVec("dependenciesKind", depKinds);
      closeTag(true);
    }
    closeTag();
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
  void generateDynamicDependencies (ModelOp modelOp);

  void emitXML();
  std::string getType(VariableOp var);
  std::string getCausality(VariableOp var);
  std::string getVariability(VariableOp var);
  llvm::SmallVector<std::variant<bool, int64_t, double>> getStartValue(VariableOp var);
  llvm::SmallVector<unsigned> getDimensions(VariableOp var);
  llvm::SmallVector<unsigned> getInitialDependencies (llvm::StringRef var);
  
  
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
  emitXML();   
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
  
  // assign Model name
  info.modelName = modelOp.getSymName();
  // assign for each variable a valueReference
  int i = 0;
  for(auto var: vars){
    llvm::StringRef varName = var.getSymName();
    info.variables[varName].valueReference = i++;
    info.variables[varName].causality = getCausality(var);
    info.variables[varName].variability = getVariability(var);
    info.variables[varName].type = getType(var);
    info.variables[varName].dimensions = getDimensions(var);
    info.variables[varName].startValue = getStartValue(var);
  }
  generateDependenciesMap(modelOp);
  // map the derivatives to derived variable
  for(auto der : modelOp.getDerivativesMap().getDerivedVariables()){
    info.variables[modelOp.getDerivativesMap().getDerivative(der).value().getRootReference()].derived = der.getRootReference();
  }
  generateDynamicDependencies(modelOp);
  // assign initial dependencies for unknown variables
  for(auto unknown : info.unknowns){
    info.variables[unknown].initialDep = getInitialDependencies(unknown);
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
    for(auto initialEq : initialEqs){
      if(initialEq.getMatch().name.getRootReference() == unknown){
        
        for(auto varGet : initialEq.getTemplate().getOps<VariableGetOp>()){
          // add variables which get is present in the initial eq
          if(varGet.getVariable() != unknown){
            info.variables[unknown].dependencies.push_back(varGet.getVariable().str());
          }
        }    
      }
    }
  }
}

void GenerateFMUXMLPass::generateDynamicDependencies(ModelOp modelOp){
  // Generate Dynamic Dependencies
  llvm::SmallVector<EquationInstanceOp> dynamicEqs;
  llvm::SmallSetVector<unsigned, 1> dependencies;

  modelOp.collectMainEquations(dynamicEqs);

  for(auto unknown : info.unknowns){
    if(!info.variables[unknown].derived.empty()){
      for(auto eq : dynamicEqs){
        if(eq.getMatch().name.getRootReference() == unknown){
          for(auto varGet : eq.getTemplate().getOps<VariableGetOp>()){
            // add variables which get is present in the initial eq
            FMUVariable var = info.variables[varGet.getVariable()];
            if(varGet.getVariable() != unknown && var.variability.empty()){ // implicit var
              // info.variables[unknown].dynamicDep.push_back(var.valueReference);
              dependencies.insert(var.valueReference); // no duplicate
            }
          }
          info.variables[unknown].dynamicDep = dependencies.takeVector();
        }
      }
    }
  }
}

void GenerateFMUXMLPass::emitXML() {

  XmlBuilder xml(ostream? *ostream : llvm::outs());
  xml.addHeader();
  // open the main tag
  xml.addModelDescriptionSection(info);
  // add <CoSimulation>
  xml.addCosimulationSection(info);

  // add <ModelVariables>
  xml.addModelVariablesSection(info);
  
  // add <ModelStructure>
  xml.addModelStructureSection(info);
  
  // close
  xml.closeTag(false, true);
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

llvm::SmallVector<std::variant<bool, int64_t, double>> GenerateFMUXMLPass::getStartValue(VariableOp var){
  if(auto startOp = startOps[var.getSymName()]){
    if(!startOp.getImplicit()){
      mlir::Block &block = startOp.getBodyRegion().front();
      // check first Operand of the last YieldOp (if ConstantOp OK)
      auto op = mlir::dyn_cast<YieldOp>(block.getTerminator());
      // add start attr only if constant type
      if(auto c = op.getOperand(0).getDefiningOp<ConstantOp>()){ 
        auto valueAttr = c.getValue();
        return llvm::TypeSwitch<mlir::Type, llvm::SmallVector<std::variant<bool, int64_t, double>>>(valueAttr.getType())
          .Case<RealType>([&](auto t) -> llvm::SmallVector<std::variant<bool, int64_t, double>>{
              auto value = mlir::dyn_cast<RealAttr>(valueAttr).getValue();
              return {value.convertToDouble()};
            })
          .Case<IntegerType>([&](auto t) -> llvm::SmallVector<std::variant<bool, int64_t, double>>{
              auto value = mlir::dyn_cast<IntegerAttr>(valueAttr).getValue();
              return {value.getSExtValue()};
            })
          .Case<BooleanType>([&](auto t) -> llvm::SmallVector<std::variant<bool, int64_t, double>>{
              auto value = mlir::dyn_cast<BooleanAttr>(valueAttr).getValue();
              return {value};
            })
          .Case<mlir::TensorType>([&](auto t) -> llvm::SmallVector<std::variant<bool, int64_t, double>>{
            llvm::SmallVector<std::variant<bool, int64_t, double>> result;  
            if(auto valuesAttr = mlir::dyn_cast<DenseRealElementsAttr>(valueAttr)){
                for(auto v : valuesAttr.getValues()){
                  result.push_back(v.convertToDouble());
                }
              }
              if(auto valuesAttr = mlir::dyn_cast<DenseIntegerElementsAttr>(valueAttr)){
                for(auto v : valuesAttr.getValues()){
                  result.push_back(v);
                }
              }
              if(auto valuesAttr = mlir::dyn_cast<DenseBooleanElementsAttr>(valueAttr)){
                for(auto v : valuesAttr.getValues()){
                  result.push_back(v);
                }
              }
              
              return result;
            })
          .Default([&](auto t) -> llvm::SmallVector<std::variant<bool, int64_t, double>>{
              valueAttr.getType().dump();
              return {};
            });
      }
    }
  }
  // add variables without start value in unknows
  info.unknowns.push_back(var.getSymName().str());
  return {};
}

llvm::SmallVector<unsigned> GenerateFMUXMLPass::getDimensions(VariableOp var){
  llvm::SmallVector<unsigned> dimensions;
  for(auto v : var.getVariableType().getShape()){
    dimensions.push_back(v);
  }
  return dimensions;
}

llvm::SmallVector<unsigned> GenerateFMUXMLPass::getInitialDependencies(llvm::StringRef var){
  llvm::SmallSetVector<unsigned, 1> dependencies;
  auto deps = info.variables[var].dependencies;
  if(!deps.empty()){
    for(auto dep : deps){
      FMUVariable depVar = info.variables[dep];
      if(depVar.dependencies.empty()){
        //dependencies.push_back(info.valueReferences[dep]);
        // except dependecy to state variable 
        if(!depVar.causality.empty()) {
          dependencies.insert(depVar.valueReference);
        }
      }else{
        //dependencies.append(getInitialDependencies(dep));
        auto parentDep = getInitialDependencies(dep);
        dependencies.insert(parentDep.begin(), parentDep.end());
      }
    }
  }
  // llvm::sort(dependencies);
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