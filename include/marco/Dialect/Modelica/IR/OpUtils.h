#ifndef MARCO_DIALECT_MODELICA_IR_OPUTILS_H
#define MARCO_DIALECT_MODELICA_IR_OPUTILS_H

#include "marco/Dialect/Modelica/IR/Ops.h"
#include "mlir/IR/OpImplementation.h"

// Utilities shared by the implementations of the operations.

namespace mlir::modelica::detail {
/// Get the values yielded by a region terminated by a 'modelica.yield', and
/// check that their number is within the given bounds. An error mentioning
/// the given description of the region is emitted on failure.
mlir::FailureOr<mlir::ValueRange> getYieldedValues(mlir::Operation *op,
                                                   mlir::Region &region,
                                                   llvm::StringRef regionName,
                                                   size_t minValues,
                                                   size_t maxValues);

/// Verify that a region yields a single Boolean scalar. If 'allowVector' is
/// true, a vector of Boolean values is also accepted.
mlir::LogicalResult verifyCondition(mlir::Operation *op, mlir::Region &region,
                                    bool allowVector = false);

/// Verify that a value is a component reference, emitting an error
/// mentioning the given description of the value otherwise.
mlir::LogicalResult verifyComponentReference(mlir::Operation *op,
                                             mlir::Value value,
                                             llvm::StringRef description,
                                             bool allowDerivative = false);

/// Print the attributes of an operation, including the inherent ones stored
/// as properties, except for the elided ones.
void printAttributes(mlir::OpAsmPrinter &printer, mlir::Operation *op,
                     llvm::ArrayRef<llvm::StringRef> elidedAttrs,
                     bool withKeyword = true);

/// Parse an optional region, keeping it empty if not present.
mlir::ParseResult parseOptionalRegion(mlir::OpAsmParser &parser,
                                      mlir::Region &region);

/// Print a region, if not empty, preceded by the given keyword.
void printOptionalRegion(mlir::OpAsmPrinter &printer, mlir::Region &region,
                         llvm::StringRef keyword = {});

/// Verify the content of a modification region, which can contain at most
/// one value.
mlir::LogicalResult verifyModificationRegion(mlir::Operation *op,
                                             mlir::Region &region);

/// Parse a region, adding an empty block to it if the region is empty.
mlir::ParseResult parseRegionWithBlock(mlir::OpAsmParser &parser,
                                       mlir::Region &region);

/// Verify that a value of a record can be given to a record: the record of
/// the value must have the elements of the other one, and no other ones if
/// the records must be equivalent, as for the sides of an equation. Only the
/// instantiated records are compared, as the elements of the classes are
/// known only after their instantiation.
mlir::LogicalResult verifyRecordCompatibility(
    mlir::Operation *op, mlir::SymbolTableCollection &symbolTables,
    mlir::Type destination, mlir::Type value, bool equivalent);

//===---------------------------------------------------------------------===//
// Type inference
//===---------------------------------------------------------------------===//

/// Get the value of an Integer constant SSA value, if any.
std::optional<int64_t> getConstantIntegerValue(mlir::Value value);

/// Check that the number of operands is the expected one, emitting an error
/// otherwise.
mlir::LogicalResult checkNumOperands(std::optional<mlir::Location> location,
                                     mlir::ValueRange operands,
                                     size_t expected);

/// Get the rank of a value type. Scalars have rank zero.
int64_t getRank(mlir::Type type);

/// Get whether the type is numeric, or an array of numeric elements.
bool hasNumericElements(mlir::Type type);

/// Get the size of a dimension as determined by an Integer SSA value, if
/// the value is a constant.
int64_t getDimFromValue(mlir::Value value);

/// Get whether two dimensions may be equal.
bool areCompatibleDims(int64_t lhs, int64_t rhs);

/// Get the static dimension among two compatible ones, if any.
int64_t mergeDims(int64_t lhs, int64_t rhs);

/// Compute the shape resulting from an element-wise operation. If
/// 'allowScalar' is true, scalar operands are broadcast to the shape of the
/// other operand.
mlir::FailureOr<llvm::SmallVector<int64_t>>
getElementwiseShape(std::optional<mlir::Location> location, mlir::Type lhs,
                    mlir::Type rhs, bool allowScalar);

/// Compute the shape resulting from an element-wise operation applied to
/// multiple operands, according to the vectorization rules.
mlir::FailureOr<llvm::SmallVector<int64_t>>
getVectorizedShape(std::optional<mlir::Location> location,
                   mlir::TypeRange types);

/// Infer the type of a binary element-wise operation between numeric
/// values, with an optional fixed result element type.
mlir::LogicalResult
inferNumericElementwise(std::optional<mlir::Location> location,
                        mlir::ValueRange operands, bool allowScalar,
                        mlir::Type resultElementType,
                        llvm::SmallVectorImpl<mlir::Type> &results);

/// Infer the type of a String concatenation.
mlir::LogicalResult
inferStringConcatenation(std::optional<mlir::Location> location, mlir::Type lhs,
                         mlir::Type rhs, bool allowScalar,
                         llvm::SmallVectorImpl<mlir::Type> &results);

/// Get whether the type is String, or an array of String elements.
bool hasStringElements(mlir::Type type);

/// Infer the type of an operation transforming each numeric element of its
/// only operand into an element of the given type. A null type means that
/// the element type is preserved.
mlir::LogicalResult inferNumericMap(std::optional<mlir::Location> location,
                                    mlir::ValueRange operands,
                                    mlir::Type resultElementType,
                                    llvm::SmallVectorImpl<mlir::Type> &results);

/// Get the element type resulting from the combination of two types, that is
/// the promoted numeric type if both are numeric, or the type itself if they
/// are equal. Returns a null type if the two types can't be combined.
mlir::Type combineElementTypes(mlir::Type lhs, mlir::Type rhs);

/// Signature of the type inference functions shared by multiple operations.
#define MODELICA_INFER_FN(name)                                                \
  mlir::LogicalResult name(                                                    \
      mlir::MLIRContext *context, std::optional<mlir::Location> location,      \
      mlir::ValueRange operands, llvm::SmallVectorImpl<mlir::Type> &results)

/// Infer the type of a logical operator between Boolean operands of the same
/// shape.
MODELICA_INFER_FN(inferBooleanBinary);

/// Infer the type of an operation without operands producing a Boolean value.
MODELICA_INFER_FN(inferBooleanNullary);

/// Infer the type of a logical operator with a single Boolean operand.
MODELICA_INFER_FN(inferBooleanUnary);

/// Infer the type of a Boolean predicate with a single operand.
MODELICA_INFER_FN(inferConnectionsPredicate);

/// Infer the type of an Integer array whose dimensions are given by the
/// operands.
MODELICA_INFER_FN(inferIntegerFill);

/// Infer the type of the element-wise minimum or maximum of two values.
MODELICA_INFER_FN(inferMinMax);

/// Infer the type of a binary element-wise operation between numeric values,
/// with scalar operands broadcast to the shape of the other one.
MODELICA_INFER_FN(inferNumericBroadcast);

/// Infer the type of an operation converting each numeric element of its only
/// operand to an Integer value.
MODELICA_INFER_FN(inferNumericToInteger);

/// Infer the type of an operation converting each numeric element of its only
/// operand to a Real value.
MODELICA_INFER_FN(inferNumericToReal);

/// Infer the type of an operation preserving the type of its only numeric
/// operand.
MODELICA_INFER_FN(inferNumericUnary);

/// Infer the type of a binary element-wise operation between numeric values,
/// with scalar operands broadcast to the shape of the other one, and Real
/// results.
MODELICA_INFER_FN(inferRealBroadcast);

/// Infer the type of a relational operator between scalars of comparable
/// simple types.
MODELICA_INFER_FN(inferRelational);

/// Infer the type of an operation whose result has the type of its only
/// operand.
MODELICA_INFER_FN(inferSameAsOperand);

#undef MODELICA_INFER_FN
} // namespace mlir::modelica::detail

#endif // MARCO_DIALECT_MODELICA_IR_OPUTILS_H
