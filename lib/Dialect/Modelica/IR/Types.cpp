#include "marco/Dialect/Modelica/IR/Types.h"
#include "marco/Dialect/Modelica/IR/Dialect.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinDialect.h"
#include "mlir/IR/DialectImplementation.h"
#include "mlir/IR/TypeUtilities.h"
#include "llvm/ADT/TypeSwitch.h"

using namespace ::mlir::modelica;

//===---------------------------------------------------------------------===//
// Tablegen type definitions
//===---------------------------------------------------------------------===//

#define GET_TYPEDEF_CLASSES
#include "marco/Dialect/Modelica/IR/Types.cpp.inc"

//===---------------------------------------------------------------------===//
// Dialect
//===---------------------------------------------------------------------===//

namespace mlir::modelica {
void ModelicaDialect::registerTypes() {
  addTypes<
#define GET_TYPEDEF_LIST
#include "marco/Dialect/Modelica/IR/Types.cpp.inc"

      >();
}
} // namespace mlir::modelica

//===---------------------------------------------------------------------===//
// Types
//===---------------------------------------------------------------------===//

//===---------------------------------------------------------------------===//
// Type utilities
//===---------------------------------------------------------------------===//

namespace mlir::modelica {
bool isScalarType(mlir::Type type) {
  return mlir::isa<BooleanType, IntegerType, RealType, StringType,
                   EnumerationType, ObjectType>(type);
}

bool isNumericType(mlir::Type type) {
  return mlir::isa<IntegerType, RealType>(type);
}

bool isSimpleType(mlir::Type type) {
  return mlir::isa<BooleanType, IntegerType, RealType, StringType,
                   EnumerationType>(type);
}

llvm::ArrayRef<int64_t> getShape(mlir::Type type) {
  if (auto tensorType = mlir::dyn_cast<mlir::RankedTensorType>(type)) {
    return tensorType.getShape();
  }

  return {};
}

mlir::Type getValueType(llvm::ArrayRef<int64_t> shape, mlir::Type elementType) {
  if (shape.empty()) {
    return elementType;
  }

  return mlir::RankedTensorType::get(shape, elementType);
}

mlir::Type getPromotedNumericType(mlir::Type lhs, mlir::Type rhs) {
  if (mlir::isa<RealType>(lhs)) {
    return lhs;
  }

  if (mlir::isa<RealType>(rhs)) {
    return rhs;
  }

  return lhs;
}

std::optional<llvm::SmallVector<int64_t>>
mergeShapes(llvm::ArrayRef<int64_t> lhs, llvm::ArrayRef<int64_t> rhs) {
  if (lhs.size() != rhs.size()) {
    return std::nullopt;
  }

  llvm::SmallVector<int64_t> result;

  for (auto [lhsDim, rhsDim] : llvm::zip(lhs, rhs)) {
    if (lhsDim == mlir::ShapedType::kDynamic) {
      result.push_back(rhsDim);
    } else if (rhsDim == mlir::ShapedType::kDynamic || lhsDim == rhsDim) {
      result.push_back(lhsDim);
    } else {
      return std::nullopt;
    }
  }

  return result;
}

bool areCompatibleTypes(mlir::Type lhs, mlir::Type rhs) {
  if (lhs == rhs) {
    return true;
  }

  auto lhsTensor = mlir::dyn_cast<mlir::RankedTensorType>(lhs);
  auto rhsTensor = mlir::dyn_cast<mlir::RankedTensorType>(rhs);

  if (!lhsTensor || !rhsTensor) {
    return false;
  }

  return lhsTensor.getElementType() == rhsTensor.getElementType() &&
         mergeShapes(lhsTensor.getShape(), rhsTensor.getShape());
}

bool areCompatibleTypes(mlir::TypeRange lhs, mlir::TypeRange rhs) {
  if (lhs.size() != rhs.size()) {
    return false;
  }

  for (auto [lhsType, rhsType] : llvm::zip(lhs, rhs)) {
    if (!areCompatibleTypes(lhsType, rhsType)) {
      return false;
    }
  }

  return true;
}

bool isCoercibleTo(mlir::Type source, mlir::Type destination) {
  if (areCompatibleTypes(source, destination)) {
    return true;
  }

  mlir::Type sourceElementType = mlir::getElementTypeOrSelf(source);
  mlir::Type destinationElementType = mlir::getElementTypeOrSelf(destination);

  // Objects of different classes may be compatible according to the
  // subtyping rules, whose verification requires the lookup
  // of the classes and is thus deferred to instantiation.
  bool areObjects = mlir::isa<ObjectType>(sourceElementType) &&
                    mlir::isa<ObjectType>(destinationElementType);

  if (!areObjects && (!mlir::isa<IntegerType>(sourceElementType) ||
                      !mlir::isa<RealType>(destinationElementType))) {
    return false;
  }

  if (mlir::isa<mlir::RankedTensorType>(source) !=
      mlir::isa<mlir::RankedTensorType>(destination)) {
    return false;
  }

  return mergeShapes(getShape(source), getShape(destination)).has_value();
}
} // namespace mlir::modelica
