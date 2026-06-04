#ifndef MARCO_DIALECT_FMI3_IR_ATTRIBUTES_TD
#define MARCO_DIALECT_FMI3_IR_ATTRIBUTES_TD

include "marco/Dialect/FMI3/IR/Dialect.td"
include "mlir/IR/AttrTypeBase.td"
include "mlir/IR/BuiltinAttributeInterfaces.td"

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

#endif // MARCO_DIALECT_FMI3_IR_ATTRIBUTES_TD
