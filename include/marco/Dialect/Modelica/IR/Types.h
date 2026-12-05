#ifndef MARCO_DIALECT_MODELICA_IR_TYPES_H
#define MARCO_DIALECT_MODELICA_IR_TYPES_H

#include "marco/Dialect/Modelica/IR/TypeInterfaces.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/TypeRange.h"
#include "mlir/IR/Types.h"
#include "llvm/ADT/SmallVector.h"
#include <optional>

#define GET_TYPEDEF_CLASSES
#include "marco/Dialect/Modelica/IR/Types.h.inc"

namespace mlir::modelica {
/// Get whether the type is one of the scalar types of the dialect.
bool isScalarType(mlir::Type type);

/// Get whether the type is a scalar Integer or Real type.
bool isNumericType(mlir::Type type);

/// Get whether the type is a scalar simple type, that is Boolean, Integer,
/// Real, String or enumeration.
bool isSimpleType(mlir::Type type);

/// Get the shape of a value type. Scalars have an empty shape.
llvm::ArrayRef<int64_t> getShape(mlir::Type type);

/// Get the type of a value with the given shape and element type. An empty
/// shape leads to a scalar type.
mlir::Type getValueType(llvm::ArrayRef<int64_t> shape, mlir::Type elementType);

/// Get the type resulting from the implicit conversion of Integer values to
/// Real ones: Real if any of the two numeric types is
/// Real, Integer otherwise.
mlir::Type getPromotedNumericType(mlir::Type lhs, mlir::Type rhs);

/// Merge two shapes having the same rank, keeping the static dimensions.
std::optional<llvm::SmallVector<int64_t>>
mergeShapes(llvm::ArrayRef<int64_t> lhs, llvm::ArrayRef<int64_t> rhs);

/// Get whether two types are equal, or are both tensors having the same
/// element type and the same rank, and differing only for dimensions that
/// are dynamic in one of the two.
bool areCompatibleTypes(mlir::Type lhs, mlir::Type rhs);

/// Range version of 'areCompatibleTypes'.
bool areCompatibleTypes(mlir::TypeRange lhs, mlir::TypeRange rhs);

/// Get whether a value of type 'source' can be used where a value of type
/// 'destination' is expected, possibly through the implicit conversion of
/// Integer values to Real ones. Objects are considered
/// compatible regardless of their classes, as the verification of the
/// subtyping relation requires the lookup of the classes.
bool isCoercibleTo(mlir::Type source, mlir::Type destination);
} // namespace mlir::modelica

#endif // MARCO_DIALECT_MODELICA_IR_TYPES_H
