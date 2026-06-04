#include "marco/Dialect/FMI3/IR/Attributes.h"
#include "marco/Dialect/FMI3/IR/Dialect.h"
#include "llvm/ADT/TypeSwitch.h"

using namespace ::mlir::fmi3;

//===---------------------------------------------------------------------===//
// Tablegen attribute definitions
//===---------------------------------------------------------------------===//

#define GET_ATTRDEF_CLASSES
#include "marco/Dialect/FMI3/IR/Attributes.cpp.inc"

//===---------------------------------------------------------------------===//
// FMI3Dialect
//===---------------------------------------------------------------------===//

namespace mlir::fmi3 {
void FMI3Dialect::registerAttributes() {
  addAttributes<
#define GET_ATTRDEF_LIST
#include "marco/Dialect/FMI3/IR/Attributes.cpp.inc"
      >();
}
} // namespace mlir::fmi3

//===---------------------------------------------------------------------===//
// Attributes
//===---------------------------------------------------------------------===//

