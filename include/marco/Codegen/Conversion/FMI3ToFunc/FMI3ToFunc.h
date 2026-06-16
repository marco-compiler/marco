#ifndef MARCO_CODEGEN_CONVERSION_FMI3TOFUNC_FMI3TOFUNC_H
#define MARCO_CODEGEN_CONVERSION_FMI3TOFUNC_FMI3TOFUNC_H

#include "mlir/Conversion/LLVMCommon/TypeConverter.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Transforms/DialectConversion.h"

namespace mlir {
#define GEN_PASS_DECL_FMI3TOFUNCCONVERSIONPASS
#include "marco/Codegen/Conversion/Passes.h.inc"

std::unique_ptr<mlir::Pass> createFMI3ToFuncConversionPass();
} // namespace mlir

#endif // MARCO_CODEGEN_CONVERSION_FMI3TOFUNC_FMI3TOFUNC_H
