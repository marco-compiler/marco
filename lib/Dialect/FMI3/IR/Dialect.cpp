#include "marco/Dialect/FMI3/IR/Dialect.h"

using namespace ::mlir::fmi3;

#include "marco/Dialect/FMI3/IR/Dialect.cpp.inc"

namespace {
struct FMI3OpAsmDialectInterface : public mlir::OpAsmDialectInterface {
  explicit FMI3OpAsmDialectInterface(mlir::Dialect *dialect)
      : OpAsmDialectInterface(dialect) {}

  AliasResult getAlias(mlir::Attribute attr,
                       llvm::raw_ostream &os) const override {
    if (mlir::isa<MultidimensionalRangeAttr>(attr)) {
      os << "range";
      return AliasResult::OverridableAlias;
    }

    return AliasResult::NoAlias;
  }

  AliasResult getAlias(mlir::Type type, llvm::raw_ostream &os) const final {
    return AliasResult::NoAlias;
  }
};
} // namespace

//===---------------------------------------------------------------------===//
// FMI3 dialect
//===---------------------------------------------------------------------===//

namespace mlir::fmi3 {
void FMI3Dialect::initialize() {
  registerAttributes();
  registerTypes();

  addOperations<
#define GET_OP_LIST
#include "marco/Dialect/FMI3/IR/Ops.cpp.inc"

      >();

  addInterface<FMI3OpAsmDialectInterface>();
}
} // namespace mlir::fmi3