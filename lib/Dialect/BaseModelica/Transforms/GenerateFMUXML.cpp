#define DEBUG_TYPE "generate-fmu-xml"

#include "marco/Dialect/BaseModelica/Transforms/GenerateFMUXML.h"
#include "marco/Dialect/BaseModelica/IR/Dialect.h"
#include "llvm/Support/Debug.h"
#include "llvm/Support/Chrono.h"
#include "llvm/Support/FormatVariadic.h"
#include "llvm/ADT/TypeSwitch.h"

#include <random>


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

  // TODO InstanceToken must be stored for FMI
  llvm::StringRef generateInstanceToken(llvm::StringRef modelName){
    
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
    llvm::SmallString<38> result;
    ("{"+token+"}").toStringRef(result);
    return result;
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
      
public:
  using GenerateFMUXMLPassBase<GenerateFMUXMLPass>::GenerateFMUXMLPassBase; 
  GenerateFMUXMLPass() {}
  
  explicit GenerateFMUXMLPass(std::shared_ptr<llvm::raw_ostream> os) : ostream(os) {}

  void runOnOperation() override;

private:
  mlir::LogicalResult processModelOp(ModelOp modelOp);
  void generateStartMap(ModelOp modelOp);
  void emitXML(ModelOp modelOp);
  int64_t getScalarEquationsCount(llvm::ArrayRef<EquationInstanceOp> equations);
  std::string getType(VariableOp var);
  std::string getCausality(VariableOp var);
  std::string getVariability(VariableOp var);
  std::string getStartValue(VariableOp var);
  llvm::SmallVector<std::pair<llvm::StringRef, llvm::SmallVector<std::pair<llvm::StringRef, std::string>>>> getDimensions(VariableOp var);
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
  emitXML(modelOp);   
  return mlir::success();        
}
        
void GenerateFMUXMLPass::generateStartMap(ModelOp modelOp) {
  for (StartOp startOp : modelOp.getOps<StartOp>()) {
    assert(startOp.getVariable().getNestedReferences().empty());
    startOps[startOp.getVariable().getRootReference()] = startOp;
  }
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
  for(auto eq : initialEquations){
    eq.dump();
    llvm::errs() << eq.getMatch().name << "\n"; // << var.getSymName() << "\n";
    //llvm::errs() << "\n";
     
    // llvm::errs() << var.getDimensionsConstraints() << " " << var.getType() << "\n";
  }

  int64_t numOfScalarInitialEquations =
      getScalarEquationsCount(initialEquations);

  int64_t numOfScalarDynamicEquations =
      getScalarEquationsCount(dynamicEquations);

  llvm::errs() << "# Initial equations: " << numOfScalarInitialEquations << "\n";
  llvm::errs() << "# Dynamic equations: " << numOfScalarDynamicEquations << "\n";

  XmlBuilder xml(ostream? *ostream : llvm::outs());
  xml.addHeader();
  // open the main tag
  xml.openTag("fmiModelDescription", 
    //attrs
    {{"fmiVersion", "3"}, {"modelName", modelOp.getName().str()}, 
    {"instanceToken", xml.generateInstanceToken(modelOp.getName()).str()}, 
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

  // TODO must be stored for reference in FMI
  int id = 0;
  for(auto var : vars){
    xml.addTag(getType(var), {
      {"name", var.getSymName().str()}, {"valueReference", std::to_string(id++)},
      {"causality", getCausality(var)}, {"variability", getVariability(var)},
      {"start", getStartValue(var)} 
    }, {getDimensions(var)}, 2);
  }
  xml.closeTag("ModelVariables", 1); 
  // close
  xml.closeTag("fmiModelDescription", 0);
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
  return "";
}

llvm::SmallVector<std::pair<llvm::StringRef, llvm::SmallVector<std::pair<llvm::StringRef, std::string>>>> GenerateFMUXMLPass::getDimensions(VariableOp var){
  llvm::SmallVector<std::pair<llvm::StringRef, llvm::SmallVector<std::pair<llvm::StringRef, std::string>>>> dimensions; 
  
  for(auto v : var.getVariableType().getShape()){
    dimensions.push_back({"Dimension", {{"start", std::to_string(v)}}});
  }
  return dimensions;
}


namespace mlir::bmodelica {

std::unique_ptr<mlir::Pass> createGenerateFMUXMLPass() {
  return std::make_unique<GenerateFMUXMLPass>();
}  

std::unique_ptr<mlir::Pass> createGenerateFMUXMLPass(std::shared_ptr<llvm::raw_ostream> os) {
  return std::make_unique<GenerateFMUXMLPass>(os);
}
} // namespace mlir::bmodelica