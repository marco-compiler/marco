#ifndef MARCO_DIALECT_BASEMODELICA_TRANSFORMS_INSERTFMI3INFO_H
#define MARCO_DIALECT_BASEMODELICA_TRANSFORMS_INSERTFMI3INFO_H

#include "mlir/Pass/Pass.h"

namespace mlir::bmodelica {
#define GEN_PASS_DECL_INSERTFMI3INFOPASS
#include "marco/Dialect/BaseModelica/Transforms/Passes.h.inc"

std::unique_ptr<mlir::Pass> createInsertFMI3InfoPass();
std::unique_ptr<mlir::Pass> createInsertFMI3InfoPass(const InsertFMI3InfoPassOptions &options);
} // namespace mlir::bmodelica

#endif // MARCO_DIALECT_BASEMODELICA_TRANSFORMS_INSERTFMI3INFO_H
