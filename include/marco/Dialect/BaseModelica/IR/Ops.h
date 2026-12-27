#ifndef MARCO_DIALECT_BASEMODELICA_IR_OPS_H
#define MARCO_DIALECT_BASEMODELICA_IR_OPS_H

#include "marco/Dialect/BaseModelica/IR/Attributes.h"
#include "marco/Dialect/BaseModelica/IR/DerivativesMap.h"
#include "marco/Dialect/BaseModelica/IR/Enums.h"
#include "marco/Dialect/BaseModelica/IR/OpInterfaces.h"
#include "marco/Dialect/BaseModelica/IR/Properties.h"
#include "marco/Dialect/BaseModelica/IR/Types.h"
#include "marco/Dialect/BaseModelica/IR/VariableAccess.h"
#include "marco/Dialect/Modeling/IR/Attributes.h"
#include "marco/Modeling/AccessFunction.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Dialect.h"
#include "mlir/IR/OpDefinition.h"
#include "mlir/IR/RegionKindInterface.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/Interfaces/CallInterfaces.h"
#include "mlir/Interfaces/ControlFlowInterfaces.h"
#include "mlir/Interfaces/FunctionInterfaces.h"
#include "mlir/Interfaces/InferTypeOpInterface.h"
#include "mlir/Interfaces/LoopLikeInterface.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Interfaces/ViewLikeInterface.h"

#define GET_OP_FWD_DEFINES
#include "marco/Dialect/BaseModelica/IR/Ops.h.inc"

#define GET_OP_CLASSES
#include "marco/Dialect/BaseModelica/IR/Ops.h.inc"

namespace mlir::bmodelica {
/// Collect the patterns that bring the IR to the form expected by the
/// transformations. They don't simplify the computations, and must thus be
/// applied regardless of the optimization level.
void populateNormalizationPatterns(mlir::RewritePatternSet &patterns);
} // namespace mlir::bmodelica

#endif // MARCO_DIALECT_BASEMODELICA_IR_OPS_H
