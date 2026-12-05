#include "marco/Dialect/Modelica/IR/Dialect.h"
#include "mlir/Interfaces/FoldInterfaces.h"

using namespace ::mlir::modelica;

#include "marco/Dialect/Modelica/IR/Dialect.cpp.inc"

namespace {
/// Interface keeping the constants materialized by the folder within the
/// regions owning the expressions using them. Otherwise, constants would be
/// hoisted out of equations, statements and modifications, and even out of
/// the classes, up to the closest region isolated from above.
struct ModelicaFoldInterface : public mlir::DialectFoldInterface {
  using mlir::DialectFoldInterface::DialectFoldInterface;

  bool shouldMaterializeInto(mlir::Region *region) const final {
    // The regions of the sections contain only equations or statements, and
    // the ones of the classes only elements. The other regions, including
    // the bodies of the for, if, when and while constructs, keep the constants
    // of the values computed in them.
    return !mlir::isa<ClassInterface, EnumerationOp, EquationSectionOp,
                      AlgorithmSectionOp, InstanceOp>(region->getParentOp());
  }
};
} // namespace

namespace mlir::modelica {
//===-------------------------------------------------------------------===//
// Modelica dialect
//===-------------------------------------------------------------------===//

void ModelicaDialect::initialize() {
  registerTypes();
  registerAttributes();
  registerOperations();

  addInterfaces<ModelicaFoldInterface>();
}

mlir::Operation *ModelicaDialect::materializeConstant(mlir::OpBuilder &builder,
                                                      mlir::Attribute value,
                                                      mlir::Type type,
                                                      mlir::Location loc) {
  if (!mlir::isa<BooleanAttr, IntegerAttr, RealAttr, StringValueAttr,
                 EnumLiteralAttr, ArrayValueAttr>(value)) {
    return nullptr;
  }

  auto typedAttr = mlir::cast<mlir::TypedAttr>(value);

  if (typedAttr.getType() != type) {
    return nullptr;
  }

  return builder.create<ConstantOp>(loc, type, typedAttr);
}
} // namespace mlir::modelica
