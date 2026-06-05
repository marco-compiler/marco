#ifndef MARCO_DIALECT_FMI3_IR_OPS_TD
#define MARCO_DIALECT_FMI3_IR_OPS_TD

include "marco/Dialect/FMI3/IR/Attributes.td"
include "marco/Dialect/FMI3/IR/Enums.td"
include "marco/Dialect/FMI3/IR/Types.td"
include "marco/Dialect/FMI3/IR/Dialect.td"
include "marco/Dialect/Modeling/IR/Properties.td"
include "mlir/IR/SymbolInterfaces.td"
include "mlir/Interfaces/CallInterfaces.td"
include "mlir/Interfaces/ControlFlowInterfaces.td"
include "mlir/Interfaces/FunctionInterfaces.td"
include "mlir/Interfaces/SideEffectInterfaces.td"

//===---------------------------------------------------------------------===//
// Properties
//===---------------------------------------------------------------------===//


//===---------------------------------------------------------------------===//
// Attribute constraints
//===---------------------------------------------------------------------===//


//===---------------------------------------------------------------------===//
// FMI3 operation definitions
//===---------------------------------------------------------------------===//

class FMI3_Op<string mnemonic, list<Trait> traits = []> :
    Op<FMI3_Dialect, mnemonic, traits>;


def FMI3_VariableOp : FMI3_Op<"variable",
    [HasParent<"mlir::ModuleOp">]>
{
    let summary = "Variable of FMU Instance.";

    let description = [{
        The operation represents a variable of the FMU Instance.
    }];

    let arguments = (ins
        StrAttr:$name,
        TypeAttr:$type,
        I64ArrayAttr:$dimensions,
        I32Attr:$value_reference,
        VarCausality:$causality,
        VarVariability:$variability,
        DefaultValuedAttr<BoolAttr, "false">:$is_exact_initial,
        DefaultValuedAttr<BoolAttr, "false">:$is_algebraic
        );

    let results = (outs);

    let assemblyFormat = [{
    $name 
    `vr` `=` $value_reference 
    `causality` `=` $causality 
    `variability` `=` $variability 
    attr-dict `:` $type 
}];
}

def FMI3_ModelNameOp : FMI3_Op<"model_name",
    [HasParent<"mlir::ModuleOp">]>
{
    let summary = [{
        Operation holding the information about the name of the model.
    }];

    let description = [{
        The operation holds the information about the name of FMU instance.

        Example:

        ```mlir
        fmi3.model_name "model"
        ```
    }];

    let arguments = (ins StrAttr:$modelName);

    let assemblyFormat = "$modelName attr-dict";
}

def FMI3_ModelDescOp : FMI3_Op<"model_desc",
    [HasParent<"mlir::ModuleOp">]>
{
     let summary = [{
        Operation holding the information about the model.
    }];

    let description = [{
        The operation holds the information about the FMU instance.
    }];

    let arguments = (ins 
        StrAttr:$generationDateAndTime,
        DefaultValuedAttr<StrAttr, "\"3\"">:$fmiVersion,
        DefaultValuedAttr<StrAttr, "\"MARCO\"">:$generationTool,
        DefaultValuedAttr<StrAttr, "\"structured\"">:$naming_convention,
        DefaultValuedAttr<BoolAttr, "true">:$isCoSimulation
        );

    let assemblyFormat = "attr-dict";
}

def FMI3_CosimulationOp : FMI3_Op<"model_CoSimulation",
    [HasParent<"mlir::ModuleOp">]>
{
     let summary = [{
        Operation holding the information about Cosimulation.
    }];

    let description = [{
        The operation holds the information about the Cosimulation attrs of FMU instance.
    }];

    let arguments = (ins 
        StrAttr:$modelIdentifier,
        DefaultValuedAttr<BoolAttr, "false">:$canHandleVariableCommunicationStepSize,
        DefaultValuedAttr<BoolAttr, "false">:$needsExecutionTool,
        DefaultValuedAttr<I32Attr, "0">:$maxOutputDerivativeOrder
        );

    let assemblyFormat = "attr-dict";
}

def FMI3_NumberOfVariablesOp : FMI3_Op<"number_of_variables",
    [HasParent<"mlir::ModuleOp">]>
{
    let summary = [{
        Operation holding the information about the number of array variables.
    }];

    let description = [{
        The operation holds the information about the number of array variables
        of the simulation.

        Example:

        ```mlir
        fmi3.number_of_variables 5
        ```
    }];

    let arguments = (ins I64Attr:$numberOfVariables);

    let assemblyFormat = "$numberOfVariables attr-dict";
}

def FMI3_VariableNamesOp : FMI3_Op<"variable_names",
    [HasParent<"mlir::ModuleOp">]>
{
    let summary = [{
        Operation holding the variable names.
    }];

    let description = [{
        The operation holds the the variable names.

        Example:

        ```mlir
        fmi3.variable_names ["x", "y", "z"]
        ```
    }];

    let arguments = (ins StrArrayAttr:$names);

    let assemblyFormat = "$names attr-dict";
}

def FMI3_VariableRanksOp : FMI3_Op<"variable_ranks",
    [HasParent<"mlir::ModuleOp">]>
{
    let summary = [{
        Operation holding the variable ranks.
    }];

    let description = [{
        The operation holds the the variable ranks.

        Example:

        ```mlir
        fmi3.variable_ranks [0, 1, 2]
        ```
    }];

    let arguments = (ins I64ArrayAttr:$ranks);

    let assemblyFormat = "$ranks attr-dict";
}

def FMI3_DerivativeOp : FMI3_Op<"derivative",
    [HasParent<"mlir::ModuleOp">]>
{
    let summary = [{
        Operation holding the derived variable of the variable.
    }];
    let description = [{
        The operation holds the derived variable.
    }];
    let arguments = (ins
        I32Attr:$value_reference,
        I32Attr:$derived_vr
        );

    let assemblyFormat = "`vr` `=` $value_reference attr-dict";
}

def FMI3_OutputListOp : FMI3_Op<"outputs",
    [HasParent<"mlir::ModuleOp">]>
{
   
    let summary = [{
        Operation holding the list of the outputs' value references.
    }];
    let description = [{
        The operation holds the list of the outputs' value references.
    }]; 
    let arguments = (ins
        I32ArrayAttr:$outputs);

    let assemblyFormat = "$outputs attr-dict";
}

def FMI3_StartTimeOp : FMI3_Op<"start_time",
    [HasParent<"mlir::ModuleOp">]>
{
    let arguments = (ins OptionalAttr<F64Attr>:$start_time);
    let assemblyFormat = "($start_time^) : (`unspecified`)? attr-dict";
}

def FMI3_EndTimeOp : FMI3_Op<"end_time",
    [HasParent<"mlir::ModuleOp">]>
{
    let arguments = (ins OptionalAttr<F64Attr>:$end_time);
    let assemblyFormat = "($end_time^) : (`unspecified`)? attr-dict";
}

def FMI3_InstantiationTokenOp : FMI3_Op<"instantiation_token",
    [HasParent<"mlir::ModuleOp">]>
{
    let summary = [{
        Operation holding the information about the instance token of the FMU instance.
    }];

    let description = [{
        The operation holds the information about the uuid instance token of the FMU instance.
    }];
    let arguments = (ins StrAttr:$instantiation_token);
    let assemblyFormat = "$instantiation_token attr-dict";
}

def FMI3_InitialDepOp : FMI3_Op<"initial_dep",
    [HasParent<"mlir::ModuleOp">]>
{
    let summary = [{
        Operation holding the indices of the variables which the variable is dependent on before the simulation.
    }];

    let description = [{
        The operation holds the list of the variables which the variable is dependent on before the simulation.
    }];

    let arguments = (ins 
        I32Attr:$value_reference,
        I32ArrayAttr:$initial_deps);

    let assemblyFormat = "`vr` `=` $value_reference attr-dict";
}

def FMI3_DynamicDepOp : FMI3_Op<"dynamic_dep",
    [HasParent<"mlir::ModuleOp">]>
{
    let summary = [{
        Operation holding the indices of the variables which the variable is dependent on during the simulation.
    }];

    let description = [{
        The operation holds the list of the variables which the variable is dependent on during the simulation.
    }];

    let arguments = (ins 
        I32Attr:$value_reference,
        I32ArrayAttr:$dynamic_deps);

    let assemblyFormat = "`vr` `=` $value_reference attr-dict";
}

def FMI3_StartOp : FMI3_Op<"start",
    [HasParent<"mlir::ModuleOp">]>
{
    let summary = [{
        Operation holding the start value of the variable.
    }];

    let description = [{
        The operation holds the start value of the variable.
    }];

    let arguments = (ins 
        I32Attr:$value_reference,
        TypeAttr:$type,
        OptionalAttr<AnyAttr>:$start_value);

    let assemblyFormat = "`vr` `=` $value_reference attr-dict `:` $type";
}

def FMI3_InitialUnknownOp : FMI3_Op<"unknown",
    [HasParent<"mlir::ModuleOp">]>
{
    let summary = [{
        Operation holding the initial unknown variables.
    }];

    let description = [{
        The operation holds the list of variables without start values.
    }];

    let arguments = (ins
        I32ArrayAttr:$unknowns
    );

    let assemblyFormat = "$unknowns attr-dict";
}
#endif // MARCO_DIALECT_FMI3_IR_OPS_TD
