#ifndef MARCO_DIALECT_FMI3_OPS_H
#define MARCO_DIALECT_FMI3_OPS_H

#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Dialect.h"
#include "mlir/IR/OpDefinition.h"
#include "mlir/IR/RegionKindInterface.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/Interfaces/CallInterfaces.h"
#include "mlir/Interfaces/ControlFlowInterfaces.h"
#include "mlir/Interfaces/FunctionInterfaces.h"

#include "marco/Dialect/FMI3/IR/Attributes.h"
#include "marco/Dialect/FMI3/IR/Properties.h"
#include "marco/Dialect/FMI3/IR/Types.h"

#define GET_OP_CLASSES
#include "marco/Dialect/FMI3/IR/Ops.h.inc"

#endif // MARCO_DIALECT_FMI3_OPS_H
