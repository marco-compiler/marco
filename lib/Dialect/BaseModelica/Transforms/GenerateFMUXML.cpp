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
using StartValuesType = std::variant<llvm::SmallVector<bool>,llvm::SmallVector<int64_t>, llvm::SmallVector<double>>;

struct FMUVariable{
  unsigned int valueReference;
  std::string type;
  llvm::StringRef derived;
  std::string causality;
  std::string variability;
  std::string initial;
  bool algebraic = false;
  llvm::SmallVector<unsigned int> initialDep;
  llvm::SmallVector<unsigned int> dynamicDep;
  llvm::SmallVector<unsigned int> dimensions;
  StartValuesType startValue;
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
  llvm::SmallVector<std::string> states;
  llvm::StringMap<llvm::SmallVector<std::string>> initialDependencies;
  llvm::StringMap<llvm::SmallVector<std::string>> dynamicDependencies;
  //llvm::StringMap<llvm::SmallVector<std::string>> dependencies;
  double startTime, endTime;
};
}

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
    if(!attrValues.empty()){
      os << " " << attrName << "=\"";
      os << llvm::formatv("{0:$[ ]}", llvm::make_range(attrValues.begin(), attrValues.end()));
      os << "\"";
    }
  }

  void printAttrVariant(llvm::StringRef attrName, const StartValuesType &attrValues){
    std::visit([&](auto&& arg) {
          if(!arg.empty()){
            os << " " << attrName << "=\"";
            os << llvm::formatv("{0:$[ ]}", llvm::make_range(arg.begin(), arg.end()));
            os << "\"";
          }
    }, attrValues);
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

  static std::string getTime(){
    llvm::sys::TimePoint<> time = std::chrono::system_clock::now();
    std::string date = llvm::formatv("{0:%Y-%m-%dT%H:%M:%SZ}", time).str();
    return date;
  }

  void addModelDescriptionSection(const FMUInfo &info){
    openTag("fmiModelDescription", 
    //attrs
    {{"fmiVersion", "3"}, {"modelName", info.modelName}, 
    {"instanceToken", info.instanceToken}, 
    {"generationTool", "MARCO"}, {"generationDateAndTime", getTime()},
    {"variableNamingConvention", "structured"}});
  }

  void addCosimulationSection(const FMUInfo &info){
    addTag("CoSimulation",
    // CoSimulation attrs 
    {{"modelIdentifier", info.modelName}, 
    {"canHandleVariableCommunicationStepSize", "true"},
    {"needsExecutionTool", "false"},
    {"maxOutputDerivativeOrder", "1"}
    }, {});
  }

  void addDefaultExperiment(const FMUInfo &info){
    addTag<float>("DefaultExperiment",
    {{"startTime", info.startTime}, 
    {"stopTime", info.endTime},
    {"tolerance", 0.0001},
    }, {});
  }

  void addModelVariablesSection(const FMUInfo &info){
    openTag("ModelVariables", {});
    for(auto var : info.variables.keys()){
      FMUVariable variable = info.variables.lookup(var);
    
      openTag(variable.type, {{"name", var.str()}}, false);
      printAttr("valueReference", variable.valueReference);
      printAttrs<std::string>({{"causality", variable.causality}, {"variability", variable.variability},
      {"initial", variable.initial}});
      printAttrVariant("start", variable.startValue);
      if(!variable.derived.empty()){
        printAttr("derivative", info.variables.lookup(variable.derived).valueReference);
      }
      closeTag(variable.dimensions.size()==0);
      for(auto dim : variable.dimensions){
        addTag<unsigned int>("Dimension", {{"start", dim}});
      }
      if(variable.dimensions.size()>0){
        closeTag();
      }
    }
    closeTag();
  }

  void addModelStructureSection(const FMUInfo &info){
    // open <ModelStructure>
    openTag("ModelStructure", {});
    
    auto printMSTags = [&] (llvm::StringRef tagName, const FMUVariable &variable, llvm::ArrayRef<unsigned> deps){
      openTag<unsigned int>(tagName, {
      {"valueReference", variable.valueReference}}, false);
      printAttrVec<unsigned int>("dependencies", deps);
      llvm::SmallVector<std::string> depKinds(deps.size(), "dependent");
      printAttrVec<std::string>("dependenciesKind", depKinds);
      closeTag(true);
    };

    for(auto output : info.outputs) {
      printMSTags("Output", info.variables.lookup(output), info.variables.lookup(output).dynamicDep);
    }

    for(auto var : info.variables.keys()){
      FMUVariable variable = info.variables.lookup(var);
      if(!variable.derived.empty()){
        printMSTags("ContinuousStateDerivative", variable, variable.dynamicDep);
      }
    }

    for(auto unknown : info.unknowns) {
      if(!info.variables.lookup(unknown).algebraic){
        printMSTags("InitialUnknown", info.variables.lookup(unknown), info.variables.lookup(unknown).initialDep);
      }  
    }

    // for(auto output : info.outputs){
    //   openTag<unsigned>("Output", {{"valueReference", info.variables.lookup(output).valueReference}}, false);
    //   printAttrVec<unsigned>("dependencies", info.variables.lookup(output).dynamicDep);
    //   llvm::SmallVector<std::string> depKinds(variable.dynamicDep.size(), "dependent");
    //   printAttrVec<std::string>("dependenciesKind", depKinds);
    //   closeTag(true);
    // }
    // for(auto var : info.variables.keys()){
    //   FMUVariable variable = info.variables.lookup(var);
    //   if(!variable.derived.empty()){
    //     openTag<unsigned>("ContinuousStateDerivative", {
    //       {"valueReference", variable.valueReference}}, false);
    //     printAttrVec<unsigned>("dependencies", variable.dynamicDep);
    //     llvm::SmallVector<std::string> depKinds(variable.dynamicDep.size(), "dependent");
    //     printAttrVec<std::string>("dependenciesKind", depKinds);
    //     closeTag(true);
    //   }
    // }
    // for(auto unknown : info.unknowns){
    //   FMUVariable variable = info.variables.lookup(unknown);
    //   openTag<unsigned>("InitialUnknown", {
    //     {"valueReference", variable.valueReference}}, false);
    //   printAttrVec<unsigned>("dependencies", variable.initialDep);
    //   llvm::SmallVector<std::string> depKinds(variable.initialDep.size(), "dependent");
    //   printAttrVec<std::string>("dependenciesKind", depKinds);
    //   closeTag(true);
    // }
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
  void setExperimentTime(ModelOp modelOp);

  void emitXML();
  std::string getType(VariableOp var);
  std::string getCausality(VariableOp var);
  std::string getVariability(VariableOp var);
  StartValuesType getStartValue(VariableOp var);
  llvm::SmallVector<unsigned int> getDimensions(VariableOp var);
  llvm::SmallVector<unsigned int> getInitialDependencies (llvm::StringRef var);
  llvm::SmallVector<unsigned int> getDynamicDependencies (llvm::StringRef var);
  StartValuesType getStartValuesType(const mlir::TypedAttr &valueAttr);
  
  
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
  modelOp.walk([&](StartOp startOp) {
    if(!startOp.getEach()){
      startOps[startOp.getVariable().getRootReference()] = startOp;
    }
  });
  
}

void GenerateFMUXMLPass::generateFMUInfo(ModelOp modelOp) {
  llvm::SmallVector<VariableOp> vars;
  modelOp.collectVariables(vars);
  
  // assign Model name
  info.modelName = modelOp.getSymName();

  // create the Time variable independent with valueReference = 0
  llvm::StringRef time = "time";
  info.variables[time].valueReference = 0;
  info.variables[time].causality = "independent";
  info.variables[time].type = "Float64";

  // assign for each variable a valueReference
  int i = 1;
  for(auto var: vars){
    llvm::StringRef varName = var.getSymName();
    info.variables[varName].valueReference = i++;
    info.variables[varName].causality = getCausality(var);
    info.variables[varName].variability = getVariability(var);
    info.variables[varName].type = getType(var);
    info.variables[varName].dimensions = getDimensions(var);
    info.variables[varName].startValue = getStartValue(var);
  }
  // map the derivatives to derived variable
  for(auto der : modelOp.getDerivativesMap().getDerivedVariables()){
    info.variables[modelOp.getDerivativesMap().getDerivative(der).value().getRootReference()].derived = der.getRootReference();
    info.states.push_back(der.getRootReference().str());
    // llvm::errs() << info.states.back() << " is a State Variable.\n";
  }
  generateDependenciesMap(modelOp);
  // assign dependencies for unknown variables
  for(auto unknown : info.unknowns){
    info.variables[unknown].initialDep = getInitialDependencies(unknown);
    info.variables[unknown].dynamicDep = getDynamicDependencies(unknown);
  }

  // generate a instanceToken
  info.instanceToken = generateInstanceToken(modelOp.getSymName());
  // Set experiment start time and end time
  setExperimentTime(modelOp);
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
  llvm::SmallVector<EquationInstanceOp> dynamicEqs;

  modelOp.collectInitialEquations(initialEqs);
  modelOp.collectDynamicEquations(dynamicEqs);

  for(auto unknown : info.unknowns){
    for(auto initialEq : initialEqs){
      if(initialEq.getMatch().name.getRootReference() == unknown){
        for(auto varGet : initialEq.getTemplate().getOps<VariableGetOp>()){
          // add variables which get is present in the initial eq
          if(varGet.getVariable() != unknown){
            info.initialDependencies[unknown].push_back(varGet.getVariable().str());
          }
        }    
      }
    }
    for(auto dynamicEq : dynamicEqs) {
      if(dynamicEq.getMatch().name.getRootReference() == unknown){
        for(auto varGet : dynamicEq.getTemplate().getOps<VariableGetOp>()){
          // add variables which get is present in the dynamic eq
          if(varGet.getVariable() != unknown){
            info.dynamicDependencies[unknown].push_back(varGet.getVariable().str());
          }
        }
        // find the algebraic variables
        if(info.variables[unknown].causality.empty() && info.variables[unknown].derived.empty()){
          // llvm::errs() << unknown << " is an Algebraic Variable.\n";
          info.variables[unknown].algebraic = true;
        }    
      }
    }
  }
}

void GenerateFMUXMLPass::setExperimentTime(ModelOp modelOp){
  std::optional<mlir::FloatAttr> startTime, endTime;
  if (auto startTimeInner = modelOp->getAttrOfType<mlir::FloatAttr>(
              modelOp.getExperimentStartTimeAttrName())) {
        startTime = startTimeInner;
      }
  if (auto endTimeInner = modelOp->getAttrOfType<mlir::FloatAttr>(
              modelOp.getExperimentEndTimeAttrName())) {
        endTime = endTimeInner;
  }
  info.startTime = startTime.has_value()? startTime.value().getValue().convertToDouble() : 0;
  info.endTime = endTime.has_value()? endTime.value().getValue().convertToDouble() : 10;   
}

void GenerateFMUXMLPass::emitXML() {

  XmlBuilder xml(ostream? *ostream : llvm::outs());
  xml.addHeader();
  // open the main tag
  xml.addModelDescriptionSection(info);
  // add <CoSimulation>
  xml.addCosimulationSection(info);
  // add <DefaultExperiment>
  xml.addDefaultExperiment(info);
  // add <ModelVariables>
  xml.addModelVariablesSection(info);
  
  // add <ModelStructure>
  xml.addModelStructureSection(info);
  
  // close
  xml.closeTag(false, true);
}

std::string GenerateFMUXMLPass::getType(VariableOp var){
  return llvm::TypeSwitch<mlir::Type, std::string>(
      var.getType().getElementType()
    ).Case<RealType>([](auto t){return "Float64";})
    .Case<IntegerType>([](auto t){return "Int32";})
    .Case<BooleanType>([](auto t){return "Boolean";})
    .Default([&](auto t){ 
      var.getType().getElementType().dump(); 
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
    return "";  // local state
}

std::string GenerateFMUXMLPass::getVariability(VariableOp var){
  if(var.isConstant()){
      return "constant";
    }else if(var.isDiscrete()){
      return "discrete";
    }else{
      if(var.isParameter()){
        return "fixed";
      }
      return ""; // continuous
    }
}

StartValuesType GenerateFMUXMLPass::getStartValue(VariableOp var){
  if(auto startOp = startOps[var.getSymName()]){
    if(!startOp.getImplicit()){
      mlir::Block &block = startOp.getBodyRegion().front();
      // check first Operand of the last YieldOp (if ConstantOp OK)
      auto op = mlir::dyn_cast<YieldOp>(block.getTerminator());
      // add start attr only if constant type
      if(auto c = op.getOperand(0).getDefiningOp<ConstantOp>()){ 
        if((info.variables[var.getSymName()].causality.empty() || var.isOutput()) && startOp.getFixed()){ // local or output
          info.variables[var.getSymName()].initial = "exact";
        }
        auto valueAttr = c.getValue();
        return getStartValuesType(valueAttr);
      }else if(var.isParameter()){
        // change parameter to calculatedParameter (if no ConstantOp)
        info.variables[var.getSymName()].causality="calculatedParameter";
      }
    } 
    // add variables without start value in unknows
    info.unknowns.push_back(var.getSymName().str());
  }
  
  return {};
}

StartValuesType GenerateFMUXMLPass::getStartValuesType(const mlir::TypedAttr &valueAttr){
  return llvm::TypeSwitch<mlir::Type, StartValuesType>(valueAttr.getType())
    .Case<RealType>([&](auto t) -> llvm::SmallVector<double>{
      auto value = mlir::dyn_cast<RealAttr>(valueAttr).getValue();
      return {value.convertToDouble()};
    })
    .Case<IntegerType>([&](auto t) -> llvm::SmallVector<int64_t>{
      auto value = mlir::dyn_cast<IntegerAttr>(valueAttr).getValue();
        return {value.getSExtValue()};
    })
    .Case<BooleanType>([&](auto t) -> llvm::SmallVector<bool>{
      auto value = mlir::dyn_cast<BooleanAttr>(valueAttr).getValue();
      return {value};
    })
    .Case<mlir::TensorType>([&](auto t) -> StartValuesType{
      if(auto valuesAttr = mlir::dyn_cast<DenseRealElementsAttr>(valueAttr)){
        llvm::SmallVector<double> result;
        for(auto v : valuesAttr.getValues()){
          result.push_back(v.convertToDouble());
        }
        return result;
      }
      if(auto valuesAttr = mlir::dyn_cast<DenseIntegerElementsAttr>(valueAttr)){
        llvm::SmallVector<int64_t> result;   
        for(auto v : valuesAttr.getValues()){
          result.push_back(v);
        }
        return result;
      }
      if(auto valuesAttr = mlir::dyn_cast<DenseBooleanElementsAttr>(valueAttr)){
        llvm::SmallVector<bool> result;  
        for(auto v : valuesAttr.getValues()){
          result.push_back(v);
        }
        return result;
      }
      return {};
    })
    .Default([&](auto t) -> StartValuesType {
      return {};
    });
}

llvm::SmallVector<unsigned int> GenerateFMUXMLPass::getDimensions(VariableOp var){
  llvm::SmallVector<unsigned> dimensions;
  for(auto v : var.getType().getShape()){
    dimensions.push_back(v);
  }
  return dimensions;
}

llvm::SmallVector<unsigned int> GenerateFMUXMLPass::getInitialDependencies(llvm::StringRef var){
  llvm::SmallSetVector<unsigned int, 1> dependencies;
  auto deps = info.initialDependencies.lookup(var);
  if(!deps.empty()){
    for(auto dep : deps){
      FMUVariable depVar = info.variables[dep];
      if(info.initialDependencies.lookup(dep).empty()){
        //dependencies.push_back(info.valueReferences[dep]);
        // except dependecy to state variable 
        if(!depVar.causality.empty()) {
          dependencies.insert(depVar.valueReference);
        }
      }else{
        // do not solve parameter's dependencies
        if(depVar.causality != "calculatedParameter"){  
          auto parentDep = getInitialDependencies(dep);
          dependencies.insert(parentDep.begin(), parentDep.end());
        }
      }
    }
  }
  // llvm::sort(dependencies);
  //dependencies.erase(std::unique(dependencies.begin(), dependencies.end()), dependencies.end());
  return dependencies.takeVector();
}

llvm::SmallVector<unsigned int> GenerateFMUXMLPass::getDynamicDependencies(llvm::StringRef var){
 llvm::SmallSetVector<unsigned int, 1> dependencies;
  auto deps = info.dynamicDependencies.lookup(var);
  if(!deps.empty()){
    for(auto dep : deps){
      FMUVariable depVar = info.variables[dep];
      if(info.dynamicDependencies.lookup(dep).empty()){
        // dependecy to state variable 
        if(depVar.causality.empty() || depVar.causality == "input") {
          dependencies.insert(depVar.valueReference);
        }
      }else{
        auto parentDep = getDynamicDependencies(dep);
        dependencies.insert(parentDep.begin(), parentDep.end());
      }
    }
  }
  // llvm::sort(dependencies);
  //dependencies.erase(std::unique(dependencies.begin(), dependencies.end()), dependencies.end());
  return dependencies.takeVector();

  // // Generate Dynamic Dependencies
  // llvm::SmallVector<EquationInstanceOp> dynamicEqs;

  // modelOp.collectMainEquations(dynamicEqs);

  // for(auto unknown : info.unknowns){
  //   llvm::SmallSetVector<unsigned, 1> dependencies;
  //   // for derivatives dependencies
  //   if(!info.variables[unknown].derived.empty() ){
  //     for(auto eq : dynamicEqs){
  //       if(eq.getMatch().name.getRootReference() == unknown){
  //         for(auto varGet : eq.getTemplate().getOps<VariableGetOp>()){
  //           // add variables which get is present in the dynamic eq
  //           FMUVariable var = info.variables[varGet.getVariable()];
  //           if(varGet.getVariable() != unknown && var.causality.empty()){ // continuous variables
  //             // info.variables[unknown].dynamicDep.push_back(var.valueReference);
  //             dependencies.insert(var.valueReference); // no duplicate
  //           }
  //         }
  //         info.variables[unknown].dynamicDep = dependencies.takeVector();
  //       }
  //     }
  //   } else if(info.variables[unknown].causality=="output"){  // output dependencies
  //     for(auto eq : dynamicEqs){
  //       if(eq.getMatch().name.getRootReference() == unknown){
  //         for(auto varGet : eq.getTemplate().getOps<VariableGetOp>()){
  //           // add variables which get is present in the dynamic eq
  //           FMUVariable var = info.variables[varGet.getVariable()];
  //           if(varGet.getVariable() != unknown){ // all possible variables
  //             dependencies.insert(var.valueReference); 
  //           }
  //         }
  //         info.variables[unknown].dynamicDep = dependencies.takeVector();
  //       }
  //     }
  //   }
  // }
}

namespace mlir::bmodelica {

std::unique_ptr<mlir::Pass> createGenerateFMUXMLPass() {
  return std::make_unique<GenerateFMUXMLPass>();
}  

std::unique_ptr<mlir::Pass> createGenerateFMUXMLPass(std::shared_ptr<llvm::raw_ostream> os) {
  return std::make_unique<GenerateFMUXMLPass>(os);
}
} // namespace mlir::bmodelica