#ifndef MARCO_DIALECT_FMI3_IR_ENUMS_TD
#define MARCO_DIALECT_FMI3_IR_ENUMS_TD

include "mlir/IR/EnumAttr.td"

def VarCausality : I32EnumAttr<
    "Causality", "FMI Variable causality",
    [
        I32EnumAttrCase<"Parameter", 0, "parameter">,
        I32EnumAttrCase<"CalculatedParameter", 1, "calculatedParameter">,
        I32EnumAttrCase<"Input", 2, "input">,
        I32EnumAttrCase<"Output", 3, "output">,
        I32EnumAttrCase<"Local", 4, "local">,
        I32EnumAttrCase<"Independent", 5, "independent">,
    ]> {
    let cppNamespace = "::mlir::fmi3";
}

def VarVariability : I32EnumAttr<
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

#endif // MARCO_DIALECT_FMI3_IR_ENUMS_TD
