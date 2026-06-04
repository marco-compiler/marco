#ifndef MARCO_DIALECT_FMI3_IR_TYPES_TD
#define MARCO_DIALECT_FMI3_IR_TYPES_TD

include "marco/Dialect/FMI3/IR/Dialect.td"
include "mlir/IR/AttrTypeBase.td"
include "mlir/IR/BuiltinTypeInterfaces.td"

//===---------------------------------------------------------------------===//
// FMI3 type definitions
//===---------------------------------------------------------------------===//

// Base class for Base Modelica dialect types.
class FMI3_Type<
    string typeName,
    list<Trait> traits = [],
    string baseCppClass = "::mlir::Type">
    : TypeDef<FMI3_Dialect, typeName, traits, baseCppClass>
{
    let mnemonic = ?;
}

def StringType : FMI3_Type<"String">
{
    let summary = "String.";
    let mnemonic = "string";
    let description = "Type associated to a string.";
}

#endif // MARCO_DIALECT_FMI3_IR_TYPES_TD
