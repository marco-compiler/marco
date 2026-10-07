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
        DefaultValuedAttr<StrAttr, "\"3.0\"">:$fmiVersion,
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
        DefaultValuedAttr<BoolAttr, "true">:$canHandleVariableCommunicationStepSize,
        DefaultValuedAttr<BoolAttr, "false">:$needsExecutionTool,
        DefaultValuedAttr<BoolAttr, "true">:$canBeInstantiatedOnlyOncePerProcess,
        DefaultValuedAttr<BoolAttr, "true">:$canGetAndSetFMUState,
        DefaultValuedAttr<I32Attr, "0">:$maxOutputDerivativeOrder
        );

    let assemblyFormat = "attr-dict";
}

def FMI3_RealBitWidthOp : FMI3_Op<"real_bitwidth",
    [HasParent<"mlir::ModuleOp">]>
{
    let summary = [{
        Operation holding the information about the bit-width of Real type.
    }];

    let description = [{
        The operation holds the information about the bit-width of Real type.

        Example:

        ```mlir
        fmi3.real_bitwidth 64
        ```
    }];

    let arguments = (ins I64Attr:$bitwidth);

    let assemblyFormat = "$bitwidth attr-dict";
}

def FMI3_IntegerBitWidthOp : FMI3_Op<"int_bitwidth",
    [HasParent<"mlir::ModuleOp">]>
{
    let summary = [{
        Operation holding the information about the bit-width of Integer type.
    }];

    let description = [{
        The operation holds the information about the bit-width of Integer type.

        Example:

        ```mlir
        fmi3.int_bitwidth 64
        ```
    }];

    let arguments = (ins I64Attr:$bitwidth);

    let assemblyFormat = "$bitwidth attr-dict";
}

def FMI3_VariableSizesOp : FMI3_Op<"variable_sizes",
    [HasParent<"mlir::ModuleOp">]>
{
    let summary = [{
        Operation holding the variable sizes.
    }];

    let description = [{
        The operation holds the the variable sizes.

        Example:

        ```mlir
        fmi3.variable_sizes [1, 1, 2]
        ```
    }];

    let arguments = (ins I64ArrayAttr:$sizes);

    let assemblyFormat = "$sizes attr-dict";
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

def FMI3_InitialDependentOp : FMI3_Op<"initial_dependents",
    [HasParent<"mlir::ModuleOp">]>
{
    let summary = [{
        Operation holding the variables and the indices of the variables which are dependent on before the simulation.
    }];

    let description = [{
        The operation holds the list of the variables which have dependent variables.
    }];

    let arguments = (ins 
        I32ArrayAttr:$value_references);

    let assemblyFormat = "$value_references attr-dict";
}

def FMI3_VariableInitialDepOp : FMI3_Op<"var_initial_deps",
    [HasParent<"mlir::ModuleOp">]>
{
    let summary = [{
        Operation holding the variable initial dependencies on variables with start values.
    }];

    let description = [{
        The operation holds the list of the variable names which dependends on.
    }];

    let arguments = (ins 
        StrAttr: $var_name,
        IndexSetProperty: $var_indices,
        I32ArrayAttr: $deps);

    let assemblyFormat = "$var_name `indices` `=` custom<Indices>($var_indices) `deps` `=` $deps attr-dict";
}

def FMI3_UpdateICOp : FMI3_Op<"update_ic",
    [HasParent<"mlir::ModuleOp">, SingleBlock,
    NoTerminator]>
{
    let summary = [{
        Operation holding the initial equations of the dependent variables.
    }];

    let description = [{
        The operation holds the list of the initial equations of the dependent variables.
    }];

    let arguments = (ins);

    let results = (outs);

    let regions = (region
        SizedRegion<1>:$bodyRegion
    );

    let assemblyFormat = "$bodyRegion attr-dict";
}

def FMI3_UpdateConditionOp : FMI3_Op<"update_condition",
    [HasParent<"UpdateICOp">, SingleBlock,
    NoTerminator]>
{
    let summary = [{
        Operation holding the condition to call a ic equation/function and its call operation.
    }];

    let description = [{
        The operation holds the list of the variable dependencies of the ic eq/func and its call operation.
    }];

    let arguments = (ins
        I32ArrayAttr: $deps    
    );

    let results = (outs);

    let regions = (region
        SizedRegion<1>:$bodyRegion
    );

    let assemblyFormat = "$deps $bodyRegion attr-dict";
}

def FMI3_InitialDependentComputationOp : FMI3_Op<"initial_dependent_computation",
    [HasParent<"mlir::ModuleOp">, SingleBlock,
    NoTerminator]>
{
    let summary = [{
        Operation holding the initial equations of the dependent variables.
    }];

    let description = [{
        The operation holds the list of the initial equations of the dependent variables.
    }];

    let arguments = (ins 
        I32Attr:$value_reference);

    let results = (outs);

    let regions = (region
        SizedRegion<1>:$bodyRegion
    );

    let assemblyFormat = "$value_reference $bodyRegion attr-dict";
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

def FMI3_StartsOp : FMI3_Op<"starts",
    [HasParent<"mlir::ModuleOp">]>
{
    let summary = [{
        Operation holding the list of value reference of variables with start value.
    }];

    let description = [{
        The operation holds the list of value reference of variables with start value.
    }];

    let arguments = (ins 
        I32ArrayAttr:$value_references);

    let assemblyFormat = "$value_references attr-dict";
}

def FMI3_InitialUnknownOp : FMI3_Op<"unknowns",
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

def FMI3_FloatVarsOp : FMI3_Op<"float_vars",
    [HasParent<"mlir::ModuleOp">]>
{
    let summary = [{
        Operation holding the value reference of float type variables.
    }];

    let description = [{
        Operation holding the value reference of float type variables.
    }];

    let arguments = (ins I32ArrayAttr:$vrs, ArrayAttr:$dim, TypeAttr:$type);

    let assemblyFormat = "$vrs attr-dict `:` $type";
}

def FMI3_IntVarsOp : FMI3_Op<"int_vars",
    [HasParent<"mlir::ModuleOp">]>
{
    let summary = [{
        Operation holding the value reference of integer type variables.
    }];

    let description = [{
        Operation holding the value reference of integer type variables.
    }];

    let arguments = (ins I32ArrayAttr:$vrs, ArrayAttr:$dim, TypeAttr:$type);

    let assemblyFormat = "$vrs attr-dict `:` $type";
}

def FMI3_BoolVarsOp : FMI3_Op<"bool_vars",
    [HasParent<"mlir::ModuleOp">]>
{
    let summary = [{
        Operation holding the value reference of boolean type variables.
    }];

    let description = [{
        Operation holding the value reference of boolean type variables.
    }];

    let arguments = (ins I32ArrayAttr:$vrs, ArrayAttr:$dim, TypeAttr:$type);

    let assemblyFormat = "$vrs attr-dict `:` $type";
}

def FMI3_VariableSetterOp : FMI3_Op<"variable_setter",
    [Symbol,FunctionOpInterface,
    HasParent<"mlir::ModuleOp">]>
{
    let summary = "Setter interface for a simulation variable.";

    let description = [{
        The operation represents a function to be called to modify the value
        of a specific variable.
        It takes as argument the value to be set to the variable.
        ```
    }];

    let arguments = (ins
        SymbolNameAttr:$sym_name,
        TypeAttrOf<FunctionType>:$function_type,
        OptionalAttr<DictArrayAttr>:$arg_attrs,
        OptionalAttr<DictArrayAttr>:$res_attrs);

    let regions = (region AnyRegion:$bodyRegion);
    
    let skipDefaultBuilders = 1;
    let builders = [
        OpBuilder<(ins "::llvm::StringRef":$name, "mlir::FunctionType":$type)>
    ];

    let hasCustomAssemblyFormat = 1;
    let extraClassDeclaration = [{
        /// @name CallableOpInterface methods
        /// {

        /// Returns the region on the current operation that is callable. This may
        /// return null in the case of an external callable object, e.g. an external
        /// function.
        mlir::Region* getCallableRegion()
        {
            return isExternal() ? nullptr : &getBodyRegion();
        }

        /// Returns the results types that the callable region produces when
        /// executed.
        llvm::ArrayRef<mlir::Type> getCallableResults()
        {
            return getFunctionType().getResults();
        }

        /// }
        /// @name FunctionOpInterface methods
        /// {

        /// Returns the argument types of this function.
        llvm::ArrayRef<mlir::Type> getArgumentTypes()
        {
            return getFunctionType().getInputs();
        }

        /// Returns the result types of this function.
        llvm::ArrayRef<mlir::Type> getResultTypes()
        {
            return getFunctionType().getResults();
        }

        /// }
        /// @name SymbolOpInterface methods
        /// {

        bool isDeclaration()
        {
            return isExternal();
        }

        /// }
    }];
}

def FMI3_VariableGetterOp : FMI3_Op<"variable_getter",
    [Symbol,FunctionOpInterface,
    HasParent<"mlir::ModuleOp">]>
{
    let summary = "Getter interface for a FMI3 variable.";

    let description = [{
        The operation represents a function to be called to modify the value
        of a specific FMI3 variable.
        It takes as argument the value to be set to the variable and returns true.
        ```
    }];

    let arguments = (ins
        SymbolNameAttr:$sym_name,
        TypeAttrOf<FunctionType>:$function_type,
        OptionalAttr<DictArrayAttr>:$arg_attrs,
        OptionalAttr<DictArrayAttr>:$res_attrs);

    let regions = (region AnyRegion:$bodyRegion);
    
    let skipDefaultBuilders = 1;
    let builders = [
        OpBuilder<(ins "::llvm::StringRef":$name, "mlir::FunctionType":$type)>
    ];

    let hasCustomAssemblyFormat = 1;
    let extraClassDeclaration = [{
        /// @name CallableOpInterface methods
        /// {

        /// Returns the region on the current operation that is callable. This may
        /// return null in the case of an external callable object, e.g. an external
        /// function.
        mlir::Region* getCallableRegion()
        {
            return isExternal() ? nullptr : &getBodyRegion();
        }

        /// Returns the results types that the callable region produces when
        /// executed.
        llvm::ArrayRef<mlir::Type> getCallableResults()
        {
            return getFunctionType().getResults();
        }

        /// }
        /// @name FunctionOpInterface methods
        /// {

        /// Returns the argument types of this function.
        llvm::ArrayRef<mlir::Type> getArgumentTypes()
        {
            return getFunctionType().getInputs();
        }

        /// Returns the result types of this function.
        llvm::ArrayRef<mlir::Type> getResultTypes()
        {
            return getFunctionType().getResults();
        }

        /// }
        /// @name SymbolOpInterface methods
        /// {

        bool isDeclaration()
        {
            return isExternal();
        }

        /// }
    }];
}

def FMI3_CopyFromOp : FMI3_Op<"copy_from_variable",
    [HasParent<"VariableGetterOp">]>
{
    let summary = "Copy the variable value to the dest arg.";

    let description = [{
        Copy the variable value to the dest arg.
    }];

    let arguments = (ins 
        StrAttr: $source,
        AnyMemRef: $dest,
        TypeAttr: $variable_type
    );
    let results = (outs I1: $result);

    let assemblyFormat = "$source `to` `=` $dest attr-dict `:` type($dest)";
}

def FMI3_CopyInOp : FMI3_Op<"copy_in_variable",
    [HasParent<"VariableSetterOp">]>
{
    let summary = "Copy the source value to the variable.";

    let description = [{
        Copy the source value to the variable.
    }];

    let arguments = (ins 
        AnyMemRef: $source,
        StrAttr: $dest,
        TypeAttr: $variable_type,
        DefaultValuedAttr<BoolAttr, "false">:$is_constant,
        DefaultValuedAttr<BoolAttr, "false">:$is_calculated
    );
    let results = (outs I1: $result);

    let assemblyFormat = "$dest `from` `=` $source attr-dict `:` type($source)";
}

def FMI3_ReturnOp : FMI3_Op<"return",
    [Terminator,
    ParentOneOf<["VariableSetterOp","VariableGetterOp"]>]>
{
    let summary = "Function return operation.";

    let description = [{
        The `fmi3.return` operation represents a return operation within
        a generic function. The operand number and types must match the
        signature of the function that contains the operation.
        ```
    }];

    let arguments = (ins Variadic<AnyType>:$values);
    let results = (outs);

    let assemblyFormat = "attr-dict ($values^ `:` type($values))?";

    let builders = [
        OpBuilder<(ins)>,
    ];
}

def FMI3_VariableUpdateOp : FMI3_Op<"variable_update",
    [HasParent<"InitialDependentComputationOp">]>
{
    let summary = "Variable update operation.";

    let description = [{
        The `fmi3.variable_update` operation hold the variable to be updated and the relative indices.
        ```
    }];

    let arguments = (ins StrAttr:$variable_name, 
        IndexSetProperty:$variable_indices
    );
    let results = (outs);

    let assemblyFormat = "$variable_name `indices` `=` custom<Indices>($variable_indices) attr-dict";
} 

def FMI3_EquationCallOp : FMI3_Op<"equation_call",
    [ParentOneOf<["InitialDependentComputationOp","UpdateConditionOp"]>]>
{
    let summary = "Function call operation.";

    let description = [{
        The `fmi3.equation_call` operation represents a call operation of an equation function having its offset.
        ```
    }];

    let arguments = (ins StrAttr:$eq_name, 
        IndexSetProperty:$indices
    );
    let results = (outs);

    let assemblyFormat = "$eq_name `indices` `=` custom<Indices>($indices) attr-dict";
}

def FMI3_GetVariableOp : FMI3_Op<"var_get", [
        HasParent<"mlir::ModuleOp">,
        SingleBlock,
        NoTerminator
    ]>
{
    let summary = "fmi3 variable get reference";

    let description = [{
        Get the memref of the fmi3 variable
    }];

    let arguments = (ins 
        I32Attr:$value_reference);

    let results = (outs);

    let regions = (region
        SizedRegion<1>:$bodyRegion
    );

    let assemblyFormat = "$value_reference $bodyRegion attr-dict";

}
#endif // MARCO_DIALECT_FMI3_IR_OPS_TD
