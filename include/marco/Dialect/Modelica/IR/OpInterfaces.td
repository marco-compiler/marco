#ifndef MARCO_DIALECT_MODELICA_IR_OPINTERFACES_TD
#define MARCO_DIALECT_MODELICA_IR_OPINTERFACES_TD

include "marco/Dialect/Modelica/IR/Dialect.td"
include "mlir/IR/OpBase.td"

//===---------------------------------------------------------------------===//
// Modelica op interface definitions
//===---------------------------------------------------------------------===//

class Modelica_OpInterface<string name>
    : OpInterface<name>
{
    let cppNamespace = "::mlir::modelica";
}

def Modelica_ClassInterface : Modelica_OpInterface<"ClassInterface">
{
    let description = [{
        Interface of the operations representing the definition of a class,
        one for each class restriction. It gives access to the properties that
        don't depend on the restriction.
    }];

    let methods = [
        InterfaceMethod<
            "Get the name of the class.",
            "::llvm::StringRef", "getSymName", (ins),
            [{ return $_op.getSymName(); }]>,
        InterfaceMethod<
            "Get the body of the class.",
            "::mlir::Block *", "getBody", (ins),
            [{ return $_op.getBody(); }]>,
        InterfaceMethod<
            "Get whether the class is declared as replaceable.",
            "bool", "getReplaceable", (ins),
            [{ return $_op.getReplaceable(); }]>,
        InterfaceMethod<
            "Get whether the class is encapsulated.",
            "bool", "getEncapsulated", (ins),
            [{ return $_op.getEncapsulated(); }]>,
        InterfaceMethod<
            "Get whether the class is a short class definition.",
            "bool", "getShortDefinition", (ins),
            [{ return $_op.getShortDefinition(); }]>,
        InterfaceMethod<
            "Set whether the class is a short class definition.",
            "void", "setShortDefinition", (ins "bool":$value),
            [{ $_op.setShortDefinition(value); }]>,
        InterfaceMethod<
            "Get whether the class is a class-extends redeclaration.",
            "bool", "getClassExtends", (ins),
            [{ return $_op.getClassExtends(); }]>,
        InterfaceMethod<
            "Set whether the class is a class-extends redeclaration.",
            "void", "setClassExtends", (ins "bool":$value),
            [{ $_op.setClassExtends(value); }]>,
        InterfaceMethod<
            "Get the description string of the class.",
            "::mlir::StringAttr", "getDescriptionAttr", (ins),
            [{ return $_op.getDescriptionAttr(); }]>,
        InterfaceMethod<
            "Set the description string of the class.",
            "void", "setDescriptionAttr", (ins "::mlir::StringAttr":$value),
            [{ $_op.setDescriptionAttr(value); }]>,
        InterfaceMethod<
            "Get the annotation of the class.",
            "::mlir::DictionaryAttr", "getAnnotationAttr", (ins),
            [{ return $_op.getAnnotationAttr(); }]>,
        InterfaceMethod<
            "Set the annotation of the class.",
            "void", "setAnnotationAttr", (ins "::mlir::DictionaryAttr":$value),
            [{ $_op.setAnnotationAttr(value); }]>
    ];
}

#endif // MARCO_DIALECT_MODELICA_IR_OPINTERFACES_TD
