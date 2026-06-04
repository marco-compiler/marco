#include "marco/Dialect/FMI3/IR/Dialect.h"
#include "llvm/ADT/TypeSwitch.h"

using namespace ::mlir::fmi3;

//===---------------------------------------------------------------------===//
// Tablegen type definitions
//===---------------------------------------------------------------------===//

#define GET_TYPEDEF_CLASSES
#include "marco/Dialect/FMI3/IR/Types.cpp.inc"

//===---------------------------------------------------------------------===//
// FMI3Dialect
//===---------------------------------------------------------------------===//

namespace mlir::fmi3 {
void FMI3Dialect::registerTypes() {
  addTypes<
#define GET_TYPEDEF_LIST
#include "marco/Dialect/FMI3/IR/Types.cpp.inc"

      >();
}
} // namespace mlir::fmi3
