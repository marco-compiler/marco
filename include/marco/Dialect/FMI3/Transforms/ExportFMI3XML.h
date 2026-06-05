#ifndef MARCO_DIALECT_FMI3_TRANSFORMS_EXPORTFMI3XML_H
#define MARCO_DIALECT_FMI3_TRANSFORMS_EXPORTFMI3XML_H

#include "mlir/Pass/Pass.h"

namespace mlir::fmi3 {
#define GEN_PASS_DECL_EXPORTFMI3XMLPASS
#include "marco/Dialect/FMI3/Transforms/Passes.h.inc"

std::unique_ptr<mlir::Pass> createExportFMI3XMLPass();

std::unique_ptr<mlir::Pass> createExportFMI3XMLPass(std::shared_ptr<llvm::raw_ostream> os);
} // namespace mlir::fmi3

#endif // MARCO_DIALECT_BASEMODELICA_TRANSFORMS_EXPORTFMI3XML_H
