#ifndef MARCO_DIALECT_FMI3_IR_DIALECT_TD
#define MARCO_DIALECT_FMI3_IR_DIALECT_TD

include "mlir/IR/OpBase.td"

//===---------------------------------------------------------------------===//
// FMI3 dialect
//===---------------------------------------------------------------------===//

def Runtime_Dialect : Dialect {
    let name = "fmi3";
    let summary = "MLIR FMI3 dialect.";

    let description = [{
        MLIR FMI3 dialect for exportiong FMUs.
    }];

    let cppNamespace = "::mlir::fmi3";
    let useDefaultAttributePrinterParser = 1;
    let useDefaultTypePrinterParser = 1;

    let dependentDialects = [
        "modeling::ModelingDialect"
    ];

    let extraClassDeclaration = [{
        void registerTypes();
        void registerAttributes();
    }];
}

#endif // MARCO_DIALECT_FMI3_IR_DIALECT_TD
