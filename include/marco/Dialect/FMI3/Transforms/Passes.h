#ifndef MARCO_DIALECT_FMI3_TRANSFORMS_PASSES_H
#define MARCO_DIALECT_FMI3_TRANSFORMS_PASSES_H

#include "marco/Dialect/FMI3/Transforms/ExportFMI3XML.h"

namespace mlir::fmi3 {
/// Generate the code for registering passes.
#define GEN_PASS_REGISTRATION
#include "marco/Dialect/FMI3/Transforms/Passes.h.inc"
} // namespace mlir::fmi3

#endif // MARCO_DIALECT_FMI3_TRANSFORMS_PASSES_H
