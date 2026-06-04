#ifndef MARCO_DIALECT_FMI3_ATTRIBUTES_H
#define MARCO_DIALECT_FMI3_ATTRIBUTES_H

#include "marco/Dialect/Modeling/IR/Attributes.h"
#include "marco/Dialect/FMI3/IR/Enums.h"
#include "mlir/IR/Attributes.h"
#include "mlir/IR/BuiltinAttributeInterfaces.h"
#include "mlir/Support/StorageUniquer.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/Hashing.h"
#include "llvm/ADT/StringMap.h"
#include "llvm/ADT/StringRef.h"

namespace mlir::fmi3 {
using RangeAttr = ::mlir::modeling::RangeAttr;
using MultidimensionalRangeAttr = ::mlir::modeling::MultidimensionalRangeAttr;
} // namespace mlir::fmi3

#define GET_ATTRDEF_CLASSES
#include "marco/Dialect/FMI3/IR/Attributes.h.inc"

#endif // MARCO_DIALECT_FMI3_ATTRIBUTES_H
