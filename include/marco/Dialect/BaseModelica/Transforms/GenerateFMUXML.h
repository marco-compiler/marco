#ifndef MARCO_DIALECT_BASEMODELICA_TRANSFORMS_GENERATEFMUXML_H
#define MARCO_DIALECT_BASEMODELICA_TRANSFORMS_GENERATEFMUXML_H

#include "mlir/Pass/Pass.h"

namespace mlir::bmodelica {
#define GEN_PASS_DECL_GENERATEFMUXMLPASS
#include "marco/Dialect/BaseModelica/Transforms/Passes.h.inc"

std::unique_ptr<mlir::Pass> createGenerateFMUXMLPass();

std::unique_ptr<mlir::Pass> createGenerateFMUXMLPass(std::shared_ptr<llvm::raw_ostream> os);
} // namespace mlir::bmodelica

#endif // MARCO_DIALECT_BASEMODELICA_TRANSFORMS_GENERATEFMUXML_H
