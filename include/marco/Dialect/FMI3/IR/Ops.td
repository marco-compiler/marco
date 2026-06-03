#ifndef MARCO_DIALECT_FMI3_IR_OPS_TD
#define MARCO_DIALECT_FMI3_IR_OPS_TD

include "marco/Dialect/FMI3/IR/Attributes.td"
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
    [HasParent<"mlir::ModuleOp">, Symbol]>
{
    let summary = "Variable of FMU Instance.";

    let description = [{
        The operation represents a variable of the FMU Instance.
    }];

    let arguments = (ins
        SymbolNameAttr:$sym_name,
        TypeAttr:$type,
        I64ArrayAttr:$dimensions,
        I32Attr:$value_reference,
        VarCausalityAttr:$causality,
        VarVariabilityAttr:$variability,
        BoolAttr:$is_exact_initial,
        BoolAttr:$is_algebraic
        );

    let results = (outs);

    let assemblyFormat = "$sym_name attr-dict `:` $type";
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

    let arguments = (ins StrAttr:$name);

    let assemblyFormat = "$name attr-dict";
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

def FMI3_DerivativesMapOp : FMI3_Op<"derivatives_map",
    [HasParent<"mlir::ModuleOp">]>
{
    let summary = [{
        Operation holding the derivative index of each variable.
    }];

    let description = [{
        The operation holds the list of derivative mappings.
        The i-th element of the array contains the index of the derivative of
        variable i.
        The value -1 is used to indicate that the variable has no derivative.

        Example:

        ```mlir
        fmi3.derivatives_map [-1, 2, -1]
        ```
    }];

    let arguments = (ins I64ArrayAttr:$derivatives);

    let assemblyFormat = "$derivatives attr-dict";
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

def FMI3_InstanceTokenOp : FMI3_Op<"instance_token",
    [HasParent<"mlir::ModuleOp">]>
{
    let summary = [{
        Operation holding the information about the instance token of the FMU instance.
    }];

    let description = [{
        The operation holds the information about the uuid instance token of the FMU instance.
    }];
    let arguments = (ins StringAttr:$instance_token);
    let assemblyFormat = "$instance_token attr-dict";
}

def FMI3_InitialDepOp : FMI3<"initial_dep",
    [HasParent<"mlir::ModuleOp">]>
{
    let summary = [{
        Operation holding the indices of the variables which the variable is dependent on before the simulation.
    }];

    let description = [{
        The operation holds the list of the variables which the variable is dependent on before the simulation.
    }];

    let arguments = (ins 
        SymbolNameAttr:$sym_name,
        I64ArrayAttr:$initial_deps);

    let assemblyFormat = "$sym_name attr-dict";
}

def FMI3_DynamicDepOp : FMI3<"dynamic_dep",
    [HasParent<"mlir::ModuleOp">]>
{
    let summary = [{
        Operation holding the indices of the variables which the variable is dependent on during the simulation.
    }];

    let description = [{
        The operation holds the list of the variables which the variable is dependent on during the simulation.
    }];

    let arguments = (ins 
        SymbolNameAttr:$sym_name,
        I64ArrayAttr:$dynamic_deps);

    let assemblyFormat = "$sym_name attr-dict";
}

def FMI3_StartOp : FMI3<"start",
    [HasParent<"mlir::ModuleOp">]>
{
    let summary = [{
        Operation holding the start value of the variable.
    }];

    let description = [{
        The operation holds the start value of the variable.
    }];

    let arguments = (ins 
        SymbolNameAttr:$sym_name,
        TypeAttr:$type,
        OptionalAttr<AnyAttr>:$start_value);

    let assemblyFormat = "$sym_name attr-dict `:` $type";
}
#endif // MARCO_DIALECT_FMI3_IR_OPS_TD
