#ifndef MARCO_DIALECT_BASEMODELICA_TRANSFORMS_UPDATEFMI3INFO_H
#define MARCO_DIALECT_BASEMODELICA_TRANSFORMS_UPDATEFMI3INFO_H

#include "mlir/Pass/Pass.h"

namespace mlir::bmodelica {
#define GEN_PASS_DECL_UPDATEFMI3INFOPASS
#include "marco/Dialect/BaseModelica/Transforms/Passes.h.inc"

std::unique_ptr<mlir::Pass> createUpdateFMI3InfoPass();
} // namespace mlir::bmodelica

#endif // MARCO_DIALECT_BASEMODELICA_TRANSFORMS_UPDATEFMI3INFO_H
