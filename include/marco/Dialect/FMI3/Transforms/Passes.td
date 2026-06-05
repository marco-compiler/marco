#ifndef MARCO_DIALECT_FMI3_TRANSFORMS_PASSES_TD
#define MARCO_DIALECT_FMI3_TRANSFORMS_PASSES_TD

include "mlir/Pass/PassBase.td"
include "mlir/Rewrite/PassUtil.td"

def ExportFMI3XMLPass : Pass<"export-fmi3-xml", "mlir::ModuleOp">
{
    let summary = "Export the modelDescription.xml of an FMU";

    let description = [{
        Export the modelDescription.xml of an FMU.
    }];

    let dependentDialects = [
        "mlir::fmi3::FMI3Dialect"
    ];

    let constructor = "mlir::fmi3::createExportFMI3XMLPass()";
}

#endif // MARCO_DIALECT_FMI3_TRANSFORMS_PASSES_TD
