#ifndef MARCO_DIALECT_FMI3_IR_ATTRIBUTES_TD
#define MARCO_DIALECT_FMI3_IR_ATTRIBUTES_TD

include "marco/Dialect/FMI3/IR/Dialect.td"
include "mlir/IR/AttrTypeBase.td"
include "mlir/IR/BuiltinAttributeInterfaces.td"

include "mlir/IR/EnumAttr.td"

//===---------------------------------------------------------------------===//
// FMI3 attribute definitions
//===---------------------------------------------------------------------===//

class FMI3_Attr<
    string name,
    string attrMnemonic,
    list<Trait> traits = []>
    : AttrDef<FMI3_Dialect, name, traits>
{
    let mnemonic = attrMnemonic;
}

def FMI3_FMUInstanceDescAttr 
    : FMI3_Attr<"FMUInstance", "instance">
{
    let summary = "An FMU instance description.";
    let description = [{
        Attribute representing an FMU instance description.
    }];
    let parameters = (ins
        AttributeSelfTypeParameter<"">:$type,
        StringRefParameter<"Model Name">:$name,
        StringRefParameter<"Instance Token">:$instanceToken,
        StringRefParameter<"FMI version">:$version,
        StringRefParameter<"tool">:$generationTool,
        DefaultValuedParameter<"bool", "false">:$isStructuredVariableNamingConvention,
        DefaultValuedParameter<"bool", "false">:$isCoSimulation);

    let assemblyFormat = "`<` struct(params) `>`";
}

def FMUInstanceDescAttr
    : Attr<CPred<"$_self.isa<::mlir::fmi3::FMUInstanceDescAttr>()">,
           "FMU Instance attribute">;

def FMI3_CoSimulationAttr 
    : FMI3_Attr<"CoSimulation", "coSim">
{
    let summary = "FMI Co-Simulation capabilities.";
    let description = [{
        Attribute representing an FMU instance's Co-Simulation capabilities.
    }];
    let parameters = (ins
        AttributeSelfTypeParameter<"">:$type,
        StringRefParameter<"Model Identifier">:$modelIdentifier,
        DefaultValuedParameter<"bool", "false">:$canHandleVariableCommunicationStepSize,
        DefaultValuedParameter<"bool", "false">:$needsExecutionTool,
        DefaultValuedParameter<"uint32_t", "false">:$maxOutputDerivativeOrder);
    let assemblyFormat = "`<` struct(params) `>`";
}

def FMI3_VarCausality : I32EnumAttr<
    "Causality", "FMI Variable causality",
    [
        I32EnumAttrCase<"Parameter", 0, "parameter">,
        I32EnumAttrCase<"Calculated Parameter", 1, "calculatedParameter">,
        I32EnumAttrCase<"Input", 2, "input">,
        I32EnumAttrCase<"Output", 3, "output">,
        I32EnumAttrCase<"Local", 4, "local">,
        I32EnumAttrCase<"Independent", 5, "independent">,
    ]> {
    let cppNamespace = "::mlir::fmi3";
}

def FMI3_VarCausalityAttr
    : EnumAttr<FMI_Dialect, FMI3_VarCausality, "causality">
{
    let summary = "Variable's Causality.";
    let description = [{
        Attribute representing a variable's causality.
    }];
}

def FMI3_VarVariability : I32EnumAttr<
    "Variability", "FMI Variable variability",
    [
        I32EnumAttrCase<"Constant", 0, "constant">,
        I32EnumAttrCase<"Discrete", 1, "discrete">,
        I32EnumAttrCase<"Continuous", 2, "continuous">,
        I32EnumAttrCase<"Fixed", 3, "fixed">,
        I32EnumAttrCase<"Tunable", 4, "tunable">
    ]> {
    let cppNamespace = "::mlir::fmi3";
}

def FMI3_VarVariabilityAttr
    : EnumAttr<FMI_Dialect, FMI3_VarVariability, "variablility">
{
    let summary = "Variable's Variability.";
    let description = [{
        Attribute representing a variable's variability.
    }];
}

#endif // MARCO_DIALECT_FMI3_IR_ATTRIBUTES_TD
