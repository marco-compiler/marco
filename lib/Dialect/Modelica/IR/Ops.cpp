#include "marco/Dialect/Modelica/IR/Ops.h"
#include "marco/Dialect/Modelica/IR/ConstantFolding.h"
#include "marco/Dialect/Modelica/IR/Dialect.h"
#include "marco/Dialect/Modelica/IR/OpUtils.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/OpImplementation.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/TypeUtilities.h"
#include "llvm/ADT/StringSet.h"
#include <cmath>

using namespace ::mlir::modelica;
using namespace ::mlir::modelica::detail;

namespace {
/// Parse the types of the values of an equation side, given by the tuple
/// type of its result.
mlir::ParseResult
parseEquationSideTypes(mlir::OpAsmParser &parser,
                       llvm::SmallVectorImpl<mlir::Type> &values,
                       mlir::Type &result) {
  if (mlir::failed(parser.parseType(result))) {
    return mlir::failure();
  }

  auto tupleType = mlir::dyn_cast<mlir::TupleType>(result);

  if (!tupleType) {
    return parser.emitError(parser.getCurrentLocation(),
                            "expected a tuple type");
  }

  llvm::append_range(values, tupleType.getTypes());
  return mlir::success();
}

/// Print the types of the values of an equation side as the tuple type of
/// its result.
void printEquationSideTypes(mlir::OpAsmPrinter &printer, mlir::Operation *op,
                            mlir::TypeRange values, mlir::Type result) {
  printer << result;
}
} // namespace

#define GET_OP_CLASSES
#include "marco/Dialect/Modelica/IR/Ops.cpp.inc"

//===---------------------------------------------------------------------===//
// Modelica Dialect
//===---------------------------------------------------------------------===//

namespace mlir::modelica {
void ModelicaDialect::registerOperations() {
  addOperations<
#define GET_OP_LIST
#include "marco/Dialect/Modelica/IR/Ops.cpp.inc"
      >();
}
} // namespace mlir::modelica

//===---------------------------------------------------------------------===//
// Folding utilities
//===---------------------------------------------------------------------===//

namespace {
using IntegerFn = llvm::function_ref<std::optional<int64_t>(int64_t, int64_t)>;
using RealFn = llvm::function_ref<std::optional<double>(double, double)>;

/// Fold a binary numeric operation on scalar literals. The Integer function
/// is used when the result is Integer, and the Real one when the result is
/// Real. Unitful literals are not folded, as the units would be lost.
mlir::Attribute foldNumeric(mlir::Type elementType, mlir::Attribute lhs,
                            mlir::Attribute rhs, IntegerFn integerFn,
                            RealFn realFn) {
  if (hasUnit(lhs) || hasUnit(rhs)) {
    return {};
  }

  if (mlir::isa<IntegerType>(elementType)) {
    auto x = getIntegerValue(lhs);
    auto y = getIntegerValue(rhs);

    if (!x || !y) {
      return {};
    }

    if (auto result = integerFn(*x, *y)) {
      return IntegerAttr::get(elementType.getContext(), elementType, *result,
                              mlir::StringAttr());
    }

    return {};
  }

  if (mlir::isa<RealType>(elementType)) {
    auto x = getRealValue(lhs);
    auto y = getRealValue(rhs);

    if (!x || !y) {
      return {};
    }

    if (auto result = realFn(*x, *y)) {
      return getNumericAttr(elementType, *result);
    }
  }

  return {};
}

/// Fold an element-wise binary numeric operation.
mlir::OpFoldResult foldNumericElementwise(mlir::Type resultType,
                                          mlir::Attribute lhs,
                                          mlir::Attribute rhs,
                                          IntegerFn integerFn, RealFn realFn) {
  return foldElementwise(
      resultType, {lhs, rhs},
      [&](mlir::Type elementType, llvm::ArrayRef<mlir::Attribute> operands) {
        return foldNumeric(elementType, operands[0], operands[1], integerFn,
                           realFn);
      });
}

/// Fold an element-wise unary numeric operation. The Real function is
/// applied to the operand converted to Real, and its result is converted to
/// the result type. If the operand is Integer and an Integer function is
/// given, the Integer function is used instead.
mlir::OpFoldResult foldNumericUnary(
    mlir::Type resultType, mlir::Attribute operand,
    llvm::function_ref<std::optional<double>(double)> realFn,
    llvm::function_ref<std::optional<int64_t>(int64_t)> integerFn = nullptr) {
  return foldElementwise(
      resultType, operand,
      [&](mlir::Type elementType,
          llvm::ArrayRef<mlir::Attribute> operands) -> mlir::Attribute {
        if (hasUnit(operands[0])) {
          return {};
        }

        if (integerFn && mlir::isa<IntegerType>(elementType)) {
          if (auto x = getIntegerValue(operands[0])) {
            if (auto result = integerFn(*x)) {
              return IntegerAttr::get(elementType.getContext(), elementType,
                                      *result, mlir::StringAttr());
            }

            return {};
          }
        }

        auto x = getRealValue(operands[0]);

        if (!x) {
          return {};
        }

        if (auto result = realFn(*x)) {
          return getNumericAttr(elementType, *result);
        }

        return {};
      });
}

std::optional<int64_t> checkedAdd(int64_t x, int64_t y) {
  int64_t result;

  if (__builtin_add_overflow(x, y, &result)) {
    return std::nullopt;
  }

  return result;
}

std::optional<int64_t> checkedSub(int64_t x, int64_t y) {
  int64_t result;

  if (__builtin_sub_overflow(x, y, &result)) {
    return std::nullopt;
  }

  return result;
}

std::optional<int64_t> checkedMul(int64_t x, int64_t y) {
  int64_t result;

  if (__builtin_mul_overflow(x, y, &result)) {
    return std::nullopt;
  }

  return result;
}

std::optional<double> realAdd(double x, double y) { return x + y; }

std::optional<double> realSub(double x, double y) { return x - y; }

std::optional<double> realMul(double x, double y) { return x * y; }

std::optional<double> realDiv(double x, double y) {
  if (y == 0) {
    return std::nullopt;
  }

  return x / y;
}

std::optional<int64_t> noInteger(int64_t, int64_t) { return std::nullopt; }

/// Exponentiation of scalars.
mlir::Attribute foldPow(mlir::Type elementType, mlir::Attribute base,
                        mlir::Attribute exponent) {
  if (hasUnit(base) || hasUnit(exponent)) {
    return {};
  }

  auto x = getRealValue(base);

  if (!x) {
    return {};
  }

  if (auto n = getIntegerValue(exponent)) {
    if (*n == 0) {
      return getNumericAttr(elementType, 1);
    }

    if (*x == 0 && *n < 0) {
      return {};
    }

    return getNumericAttr(elementType, std::pow(*x, static_cast<double>(*n)));
  }

  auto y = getRealValue(exponent);

  // Negative bases with Real exponents are not folded, so that the deprecated
  // semantics for Real exponents with integer values is not relied upon.
  if (!y || *x < 0 || (*x == 0 && *y <= 0)) {
    return {};
  }

  return getNumericAttr(elementType, std::pow(*x, *y));
}

/// String concatenation of scalar literals.
mlir::Attribute foldConcatenation(mlir::Type elementType, mlir::Attribute lhs,
                                  mlir::Attribute rhs) {
  auto x = mlir::dyn_cast<StringValueAttr>(lhs);
  auto y = mlir::dyn_cast<StringValueAttr>(rhs);

  if (!x || !y) {
    return {};
  }

  return StringValueAttr::get(elementType.getContext(), elementType,
                              (x.getValue() + y.getValue()).str());
}

/// Fold an addition, which can be either numeric or a String concatenation.
mlir::OpFoldResult foldAddition(mlir::Type resultType, mlir::Attribute lhs,
                                mlir::Attribute rhs) {
  return foldElementwise(
      resultType, {lhs, rhs},
      [&](mlir::Type elementType, llvm::ArrayRef<mlir::Attribute> operands) {
        if (mlir::isa<StringType>(elementType)) {
          return foldConcatenation(elementType, operands[0], operands[1]);
        }

        return foldNumeric(elementType, operands[0], operands[1], checkedAdd,
                           realAdd);
      });
}

/// Fold a relational operator, given a predicate on the result of the
/// comparison.
mlir::OpFoldResult foldRelational(mlir::Type resultType, mlir::Attribute lhs,
                                  mlir::Attribute rhs,
                                  llvm::function_ref<bool(int)> predicate) {
  if (auto comparison = compareScalars(lhs, rhs)) {
    return BooleanAttr::get(resultType.getContext(), resultType,
                            predicate(*comparison));
  }

  return {};
}

/// Fold an element-wise Boolean operation.
mlir::OpFoldResult
foldBoolean(mlir::Type resultType, llvm::ArrayRef<mlir::Attribute> operands,
            llvm::function_ref<bool(llvm::ArrayRef<bool>)> fn) {
  return foldElementwise(
      resultType, operands,
      [&](mlir::Type elementType,
          llvm::ArrayRef<mlir::Attribute> scalars) -> mlir::Attribute {
        llvm::SmallVector<bool, 2> values;

        for (mlir::Attribute scalar : scalars) {
          auto value = getBooleanValue(scalar);

          if (!value) {
            return {};
          }

          values.push_back(*value);
        }

        return BooleanAttr::get(elementType.getContext(), elementType,
                                fn(values));
      });
}

/// Fold the binary min and max operators.
mlir::OpFoldResult foldMinMax(mlir::Type resultType, mlir::Attribute lhs,
                              mlir::Attribute rhs, bool isMin) {
  return foldElementwise(
      resultType, {lhs, rhs},
      [&](mlir::Type elementType,
          llvm::ArrayRef<mlir::Attribute> operands) -> mlir::Attribute {
        auto comparison = compareScalars(operands[0], operands[1]);

        if (!comparison) {
          return {};
        }

        bool takeLhs = isMin ? *comparison <= 0 : *comparison >= 0;
        return convertScalarAttr(takeLhs ? operands[0] : operands[1],
                                 elementType);
      });
}

/// Verify the iterators of an array constructor or of a reduction
/// expression, and get the type of the value yielded by the body.
mlir::FailureOr<mlir::Type> verifyIterators(mlir::Operation *op,
                                            mlir::ValueRange ranges,
                                            mlir::Region &body) {
  if (ranges.empty()) {
    return op->emitOpError("requires at least one iterator");
  }

  mlir::Block &block = body.front();

  if (block.getNumArguments() != ranges.size()) {
    return op->emitOpError("expected ")
           << ranges.size() << " block arguments, but got "
           << block.getNumArguments();
  }

  for (auto [range, arg] : llvm::zip(ranges, block.getArguments())) {
    auto rangeType = mlir::cast<mlir::RankedTensorType>(range.getType());

    if (rangeType.getRank() != 1) {
      return op->emitOpError("iteration ranges must be vectors, but got ")
             << rangeType;
    }

    if (arg.getType() != rangeType.getElementType()) {
      return op->emitOpError("iterator type ")
             << arg.getType() << " doesn't match the element type of range "
             << rangeType;
    }
  }

  auto yieldOp = mlir::dyn_cast<YieldOp>(block.getTerminator());

  if (!yieldOp || yieldOp.getValues().size() != 1) {
    return op->emitOpError("body must yield exactly one value");
  }

  return yieldOp.getValues()[0].getType();
}

/// Print the iterators of an array constructor or of a reduction
/// expression, together with the body.
void printIterators(mlir::OpAsmPrinter &printer, mlir::Operation *op,
                    mlir::ValueRange ranges, mlir::Region &body,
                    llvm::ArrayRef<llvm::StringRef> elidedAttrs = {}) {
  printer << " (";

  llvm::interleaveComma(
      llvm::zip(body.getArguments(), ranges), printer, [&](auto pair) {
        auto [arg, range] = pair;
        printer << arg << " in " << range << " : " << range.getType();
      });

  printer << ") -> " << op->getResultTypes()[0] << " ";
  printer.printRegion(body, false);
  printer.printOptionalAttrDictWithKeyword(op->getAttrs(), elidedAttrs);
}

/// Parse the iterators of an array constructor or of a reduction
/// expression, together with the body.
mlir::ParseResult parseIterators(mlir::OpAsmParser &parser,
                                 mlir::OperationState &result) {
  llvm::SmallVector<mlir::OpAsmParser::Argument> args;
  llvm::SmallVector<mlir::OpAsmParser::UnresolvedOperand> ranges;
  llvm::SmallVector<mlir::Type> rangeTypes;
  llvm::SMLoc rangesLoc = parser.getCurrentLocation();

  auto parseIterator = [&]() -> mlir::ParseResult {
    mlir::OpAsmParser::Argument &arg = args.emplace_back();
    mlir::OpAsmParser::UnresolvedOperand &range = ranges.emplace_back();
    mlir::Type &rangeType = rangeTypes.emplace_back();

    if (parser.parseArgument(arg) || parser.parseKeyword("in") ||
        parser.parseOperand(range) || parser.parseColonType(rangeType)) {
      return mlir::failure();
    }

    arg.type = mlir::getElementTypeOrSelf(rangeType);
    return mlir::success();
  };

  mlir::Type resultType;
  mlir::Region *body = result.addRegion();

  if (parser.parseCommaSeparatedList(mlir::AsmParser::Delimiter::Paren,
                                     parseIterator) ||
      parser.parseArrow() || parser.parseType(resultType) ||
      parser.parseRegion(*body, args) ||
      parser.parseOptionalAttrDictWithKeyword(result.attributes) ||
      parser.resolveOperands(ranges, rangeTypes, rangesLoc,
                             result.operands)) {
    return mlir::failure();
  }

  result.addTypes(resultType);
  return mlir::success();
}
} // namespace

//===---------------------------------------------------------------------===//
// ConstantOp
//===---------------------------------------------------------------------===//

namespace mlir::modelica {
mlir::LogicalResult ConstantOp::verify() {
  if (!mlir::isa<BooleanAttr, IntegerAttr, RealAttr, StringValueAttr,
                 EnumLiteralAttr, ArrayValueAttr>(getValue())) {
    return emitOpError("value must be a literal of the Modelica dialect");
  }

  return mlir::success();
}

mlir::OpFoldResult ConstantOp::fold(FoldAdaptor adaptor) {
  return getValue();
}
} // namespace mlir::modelica

//===---------------------------------------------------------------------===//
// Arithmetic operators
//===---------------------------------------------------------------------===//

namespace mlir::modelica {
mlir::LogicalResult NegateOp::inferReturnTypes(
    mlir::MLIRContext *context, std::optional<mlir::Location> location,
    Adaptor adaptor, llvm::SmallVectorImpl<mlir::Type> &inferredReturnTypes) {
  return detail::inferNumericUnary(context, location, adaptor.getOperands(),
                                   inferredReturnTypes);
}

bool NegateOp::isCompatibleReturnTypes(mlir::TypeRange lhs,
                                       mlir::TypeRange rhs) {
  return areCompatibleTypes(lhs, rhs);
}

mlir::OpFoldResult NegateOp::fold(FoldAdaptor adaptor) {
  // Negated unitful literals keep their unit, so that implicit unit
  // conversions can be applied to them.
  return foldElementwise(
      getType(), adaptor.getOperand(),
      [](mlir::Type elementType,
         llvm::ArrayRef<mlir::Attribute> operands) -> mlir::Attribute {
        if (auto x = mlir::dyn_cast<IntegerAttr>(operands[0])) {
          if (auto result = checkedSub(0, x.getValue())) {
            return IntegerAttr::get(elementType.getContext(), elementType,
                                    *result, x.getUnit());
          }

          return {};
        }

        if (auto x = mlir::dyn_cast<RealAttr>(operands[0])) {
          return RealAttr::get(elementType.getContext(), elementType,
                               -x.getValue(), x.getUnit());
        }

        return {};
      });
}

mlir::LogicalResult AddOp::inferReturnTypes(
    mlir::MLIRContext *context, std::optional<mlir::Location> location,
    Adaptor adaptor, llvm::SmallVectorImpl<mlir::Type> &inferredReturnTypes) {
  mlir::ValueRange operands = adaptor.getOperands();

  if (mlir::failed(checkNumOperands(location, operands, 2))) {
    return mlir::failure();
  }

  mlir::Type lhs = operands[0].getType();
  mlir::Type rhs = operands[1].getType();

  if (hasStringElements(lhs) && hasStringElements(rhs)) {
    return inferStringConcatenation(location, lhs, rhs, false,
                                    inferredReturnTypes);
  }

  return inferNumericElementwise(location, operands, false, nullptr,
                                 inferredReturnTypes);
}

bool AddOp::isCompatibleReturnTypes(mlir::TypeRange lhs, mlir::TypeRange rhs) {
  return areCompatibleTypes(lhs, rhs);
}

mlir::OpFoldResult AddOp::fold(FoldAdaptor adaptor) {
  return foldAddition(getType(), adaptor.getLhs(), adaptor.getRhs());
}

mlir::LogicalResult AddEWOp::inferReturnTypes(
    mlir::MLIRContext *context, std::optional<mlir::Location> location,
    Adaptor adaptor, llvm::SmallVectorImpl<mlir::Type> &inferredReturnTypes) {
  mlir::ValueRange operands = adaptor.getOperands();

  if (mlir::failed(checkNumOperands(location, operands, 2))) {
    return mlir::failure();
  }

  mlir::Type lhs = operands[0].getType();
  mlir::Type rhs = operands[1].getType();

  if (hasStringElements(lhs) && hasStringElements(rhs)) {
    return inferStringConcatenation(location, lhs, rhs, true,
                                    inferredReturnTypes);
  }

  return inferNumericElementwise(location, operands, true, nullptr,
                                 inferredReturnTypes);
}

bool AddEWOp::isCompatibleReturnTypes(mlir::TypeRange lhs,
                                      mlir::TypeRange rhs) {
  return areCompatibleTypes(lhs, rhs);
}

mlir::OpFoldResult AddEWOp::fold(FoldAdaptor adaptor) {
  return foldAddition(getType(), adaptor.getLhs(), adaptor.getRhs());
}

mlir::LogicalResult SubOp::inferReturnTypes(
    mlir::MLIRContext *context, std::optional<mlir::Location> location,
    Adaptor adaptor, llvm::SmallVectorImpl<mlir::Type> &inferredReturnTypes) {
  mlir::ValueRange operands = adaptor.getOperands();

  return inferNumericElementwise(location, operands, false, nullptr,
                                 inferredReturnTypes);
}

bool SubOp::isCompatibleReturnTypes(mlir::TypeRange lhs, mlir::TypeRange rhs) {
  return areCompatibleTypes(lhs, rhs);
}

mlir::OpFoldResult SubOp::fold(FoldAdaptor adaptor) {
  return foldNumericElementwise(getType(), adaptor.getLhs(), adaptor.getRhs(),
                                checkedSub, realSub);
}

mlir::LogicalResult SubEWOp::inferReturnTypes(
    mlir::MLIRContext *context, std::optional<mlir::Location> location,
    Adaptor adaptor, llvm::SmallVectorImpl<mlir::Type> &inferredReturnTypes) {
  return detail::inferNumericBroadcast(context, location, adaptor.getOperands(),
                                       inferredReturnTypes);
}

bool SubEWOp::isCompatibleReturnTypes(mlir::TypeRange lhs,
                                      mlir::TypeRange rhs) {
  return areCompatibleTypes(lhs, rhs);
}

mlir::OpFoldResult SubEWOp::fold(FoldAdaptor adaptor) {
  return foldNumericElementwise(getType(), adaptor.getLhs(), adaptor.getRhs(),
                                checkedSub, realSub);
}

mlir::LogicalResult MulOp::inferReturnTypes(
    mlir::MLIRContext *context, std::optional<mlir::Location> location,
    Adaptor adaptor, llvm::SmallVectorImpl<mlir::Type> &inferredReturnTypes) {
  mlir::ValueRange operands = adaptor.getOperands();

  if (mlir::failed(checkNumOperands(location, operands, 2))) {
    return mlir::failure();
  }

  mlir::Type lhs = operands[0].getType();
  mlir::Type rhs = operands[1].getType();

  if (!hasNumericElements(lhs) || !hasNumericElements(rhs)) {
    return mlir::emitOptionalError(
        location, "operands must be numeric, but got ", lhs, " and ", rhs);
  }

  mlir::Type elementType = getPromotedNumericType(
      mlir::getElementTypeOrSelf(lhs), mlir::getElementTypeOrSelf(rhs));

  // Scalar multiplication.
  if (isScalarType(lhs) || isScalarType(rhs)) {
    auto shape = getElementwiseShape(location, lhs, rhs, true);

    if (mlir::failed(shape)) {
      return mlir::failure();
    }

    inferredReturnTypes.push_back(getValueType(*shape, elementType));
    return mlir::success();
  }

  // Multiplication of matrices and vectors.
  llvm::ArrayRef<int64_t> lhsShape = getShape(lhs);
  llvm::ArrayRef<int64_t> rhsShape = getShape(rhs);

  if (lhsShape.size() > 2 || rhsShape.size() > 2) {
    return mlir::emitOptionalError(
        location,
        "multiplication is defined only between scalars, "
        "vectors and matrices, but got ",
        lhs, " and ", rhs);
  }

  if (!areCompatibleDims(lhsShape.back(), rhsShape.front())) {
    return mlir::emitOptionalError(
        location, "incompatible dimensions for multiplication: ", lhs, " and ",
        rhs);
  }

  llvm::SmallVector<int64_t> shape;

  if (lhsShape.size() == 2) {
    shape.push_back(lhsShape[0]);
  }

  if (rhsShape.size() == 2) {
    shape.push_back(rhsShape[1]);
  }

  inferredReturnTypes.push_back(getValueType(shape, elementType));
  return mlir::success();
}

bool MulOp::isCompatibleReturnTypes(mlir::TypeRange lhs, mlir::TypeRange rhs) {
  return areCompatibleTypes(lhs, rhs);
}

mlir::OpFoldResult MulOp::fold(FoldAdaptor adaptor) {
  // Only the scalar multiplication is folded.
  if (!isScalarType(getLhs().getType()) && !isScalarType(getRhs().getType())) {
    return {};
  }

  return foldNumericElementwise(getType(), adaptor.getLhs(), adaptor.getRhs(),
                                checkedMul, realMul);
}

mlir::LogicalResult MulEWOp::inferReturnTypes(
    mlir::MLIRContext *context, std::optional<mlir::Location> location,
    Adaptor adaptor, llvm::SmallVectorImpl<mlir::Type> &inferredReturnTypes) {
  return detail::inferNumericBroadcast(context, location, adaptor.getOperands(),
                                       inferredReturnTypes);
}

bool MulEWOp::isCompatibleReturnTypes(mlir::TypeRange lhs,
                                      mlir::TypeRange rhs) {
  return areCompatibleTypes(lhs, rhs);
}

mlir::OpFoldResult MulEWOp::fold(FoldAdaptor adaptor) {
  return foldNumericElementwise(getType(), adaptor.getLhs(), adaptor.getRhs(),
                                checkedMul, realMul);
}

mlir::LogicalResult DivOp::inferReturnTypes(
    mlir::MLIRContext *context, std::optional<mlir::Location> location,
    Adaptor adaptor, llvm::SmallVectorImpl<mlir::Type> &inferredReturnTypes) {
  mlir::ValueRange operands = adaptor.getOperands();

  if (mlir::failed(checkNumOperands(location, operands, 2))) {
    return mlir::failure();
  }

  mlir::Type lhs = operands[0].getType();
  mlir::Type rhs = operands[1].getType();

  if (!hasNumericElements(lhs) || !isNumericType(rhs)) {
    return mlir::emitOptionalError(
        location,
        "expected a numeric dividend and a numeric scalar "
        "divisor, but got ",
        lhs, " and ", rhs);
  }

  inferredReturnTypes.push_back(
      getValueType(getShape(lhs), RealType::get(context)));
  return mlir::success();
}

bool DivOp::isCompatibleReturnTypes(mlir::TypeRange lhs, mlir::TypeRange rhs) {
  return areCompatibleTypes(lhs, rhs);
}

mlir::OpFoldResult DivOp::fold(FoldAdaptor adaptor) {
  return foldNumericElementwise(getType(), adaptor.getLhs(), adaptor.getRhs(),
                                noInteger, realDiv);
}

mlir::LogicalResult DivEWOp::inferReturnTypes(
    mlir::MLIRContext *context, std::optional<mlir::Location> location,
    Adaptor adaptor, llvm::SmallVectorImpl<mlir::Type> &inferredReturnTypes) {
  return detail::inferRealBroadcast(context, location, adaptor.getOperands(),
                                    inferredReturnTypes);
}

bool DivEWOp::isCompatibleReturnTypes(mlir::TypeRange lhs,
                                      mlir::TypeRange rhs) {
  return areCompatibleTypes(lhs, rhs);
}

mlir::OpFoldResult DivEWOp::fold(FoldAdaptor adaptor) {
  return foldNumericElementwise(getType(), adaptor.getLhs(), adaptor.getRhs(),
                                noInteger, realDiv);
}

mlir::LogicalResult PowOp::inferReturnTypes(
    mlir::MLIRContext *context, std::optional<mlir::Location> location,
    Adaptor adaptor, llvm::SmallVectorImpl<mlir::Type> &inferredReturnTypes) {
  mlir::ValueRange operands = adaptor.getOperands();

  if (mlir::failed(checkNumOperands(location, operands, 2))) {
    return mlir::failure();
  }

  mlir::Type base = operands[0].getType();
  mlir::Type exponent = operands[1].getType();

  // Scalar exponentiation.
  if (isNumericType(base) && isNumericType(exponent)) {
    inferredReturnTypes.push_back(RealType::get(context));
    return mlir::success();
  }

  // Exponentiation of square matrices.
  llvm::ArrayRef<int64_t> shape = getShape(base);

  if (hasNumericElements(base) && shape.size() == 2 &&
      areCompatibleDims(shape[0], shape[1]) &&
      mlir::isa<IntegerType>(exponent)) {
    int64_t size = mergeDims(shape[0], shape[1]);

    inferredReturnTypes.push_back(
        getValueType({size, size}, mlir::getElementTypeOrSelf(base)));

    return mlir::success();
  }

  return mlir::emitOptionalError(
      location,
      "exponentiation requires numeric scalars, or a "
      "square matrix and an Integer exponent, but got ",
      base, " and ", exponent);
}

bool PowOp::isCompatibleReturnTypes(mlir::TypeRange lhs, mlir::TypeRange rhs) {
  return areCompatibleTypes(lhs, rhs);
}

mlir::OpFoldResult PowOp::fold(FoldAdaptor adaptor) {
  // The exponentiation of matrices is not folded.
  if (!isScalarType(getLhs().getType())) {
    return {};
  }

  if (!adaptor.getLhs() || !adaptor.getRhs()) {
    return {};
  }

  return foldPow(getType(), adaptor.getLhs(), adaptor.getRhs());
}

mlir::LogicalResult PowEWOp::inferReturnTypes(
    mlir::MLIRContext *context, std::optional<mlir::Location> location,
    Adaptor adaptor, llvm::SmallVectorImpl<mlir::Type> &inferredReturnTypes) {
  return detail::inferRealBroadcast(context, location, adaptor.getOperands(),
                                    inferredReturnTypes);
}

bool PowEWOp::isCompatibleReturnTypes(mlir::TypeRange lhs,
                                      mlir::TypeRange rhs) {
  return areCompatibleTypes(lhs, rhs);
}

mlir::OpFoldResult PowEWOp::fold(FoldAdaptor adaptor) {
  return foldElementwise(
      getType(), {adaptor.getLhs(), adaptor.getRhs()},
      [](mlir::Type elementType, llvm::ArrayRef<mlir::Attribute> operands) {
        return foldPow(elementType, operands[0], operands[1]);
      });
}
} // namespace mlir::modelica

//===---------------------------------------------------------------------===//
// Relational and logical operators
//===---------------------------------------------------------------------===//

namespace mlir::modelica {
mlir::LogicalResult
EqOp::inferReturnTypes(mlir::MLIRContext *context,
                       std::optional<mlir::Location> location, Adaptor adaptor,
                       llvm::SmallVectorImpl<mlir::Type> &inferredReturnTypes) {
  return detail::inferRelational(context, location, adaptor.getOperands(),
                                 inferredReturnTypes);
}

bool EqOp::isCompatibleReturnTypes(mlir::TypeRange lhs, mlir::TypeRange rhs) {
  return areCompatibleTypes(lhs, rhs);
}

mlir::OpFoldResult EqOp::fold(FoldAdaptor adaptor) {
  return foldRelational(getType(), adaptor.getLhs(), adaptor.getRhs(),
                        [](int cmp) { return cmp == 0; });
}

mlir::LogicalResult NotEqOp::inferReturnTypes(
    mlir::MLIRContext *context, std::optional<mlir::Location> location,
    Adaptor adaptor, llvm::SmallVectorImpl<mlir::Type> &inferredReturnTypes) {
  return detail::inferRelational(context, location, adaptor.getOperands(),
                                 inferredReturnTypes);
}

bool NotEqOp::isCompatibleReturnTypes(mlir::TypeRange lhs,
                                      mlir::TypeRange rhs) {
  return areCompatibleTypes(lhs, rhs);
}

mlir::OpFoldResult NotEqOp::fold(FoldAdaptor adaptor) {
  return foldRelational(getType(), adaptor.getLhs(), adaptor.getRhs(),
                        [](int cmp) { return cmp != 0; });
}

mlir::LogicalResult
LtOp::inferReturnTypes(mlir::MLIRContext *context,
                       std::optional<mlir::Location> location, Adaptor adaptor,
                       llvm::SmallVectorImpl<mlir::Type> &inferredReturnTypes) {
  return detail::inferRelational(context, location, adaptor.getOperands(),
                                 inferredReturnTypes);
}

bool LtOp::isCompatibleReturnTypes(mlir::TypeRange lhs, mlir::TypeRange rhs) {
  return areCompatibleTypes(lhs, rhs);
}

mlir::OpFoldResult LtOp::fold(FoldAdaptor adaptor) {
  return foldRelational(getType(), adaptor.getLhs(), adaptor.getRhs(),
                        [](int cmp) { return cmp < 0; });
}

mlir::LogicalResult LteOp::inferReturnTypes(
    mlir::MLIRContext *context, std::optional<mlir::Location> location,
    Adaptor adaptor, llvm::SmallVectorImpl<mlir::Type> &inferredReturnTypes) {
  return detail::inferRelational(context, location, adaptor.getOperands(),
                                 inferredReturnTypes);
}

bool LteOp::isCompatibleReturnTypes(mlir::TypeRange lhs, mlir::TypeRange rhs) {
  return areCompatibleTypes(lhs, rhs);
}

mlir::OpFoldResult LteOp::fold(FoldAdaptor adaptor) {
  return foldRelational(getType(), adaptor.getLhs(), adaptor.getRhs(),
                        [](int cmp) { return cmp <= 0; });
}

mlir::LogicalResult
GtOp::inferReturnTypes(mlir::MLIRContext *context,
                       std::optional<mlir::Location> location, Adaptor adaptor,
                       llvm::SmallVectorImpl<mlir::Type> &inferredReturnTypes) {
  return detail::inferRelational(context, location, adaptor.getOperands(),
                                 inferredReturnTypes);
}

bool GtOp::isCompatibleReturnTypes(mlir::TypeRange lhs, mlir::TypeRange rhs) {
  return areCompatibleTypes(lhs, rhs);
}

mlir::OpFoldResult GtOp::fold(FoldAdaptor adaptor) {
  return foldRelational(getType(), adaptor.getLhs(), adaptor.getRhs(),
                        [](int cmp) { return cmp > 0; });
}

mlir::LogicalResult GteOp::inferReturnTypes(
    mlir::MLIRContext *context, std::optional<mlir::Location> location,
    Adaptor adaptor, llvm::SmallVectorImpl<mlir::Type> &inferredReturnTypes) {
  return detail::inferRelational(context, location, adaptor.getOperands(),
                                 inferredReturnTypes);
}

bool GteOp::isCompatibleReturnTypes(mlir::TypeRange lhs, mlir::TypeRange rhs) {
  return areCompatibleTypes(lhs, rhs);
}

mlir::OpFoldResult GteOp::fold(FoldAdaptor adaptor) {
  return foldRelational(getType(), adaptor.getLhs(), adaptor.getRhs(),
                        [](int cmp) { return cmp >= 0; });
}

mlir::LogicalResult NotOp::inferReturnTypes(
    mlir::MLIRContext *context, std::optional<mlir::Location> location,
    Adaptor adaptor, llvm::SmallVectorImpl<mlir::Type> &inferredReturnTypes) {
  return detail::inferBooleanUnary(context, location, adaptor.getOperands(),
                                   inferredReturnTypes);
}

bool NotOp::isCompatibleReturnTypes(mlir::TypeRange lhs, mlir::TypeRange rhs) {
  return areCompatibleTypes(lhs, rhs);
}

mlir::OpFoldResult NotOp::fold(FoldAdaptor adaptor) {
  return foldBoolean(getType(), adaptor.getOperand(),
                     [](llvm::ArrayRef<bool> values) { return !values[0]; });
}

mlir::LogicalResult AndOp::inferReturnTypes(
    mlir::MLIRContext *context, std::optional<mlir::Location> location,
    Adaptor adaptor, llvm::SmallVectorImpl<mlir::Type> &inferredReturnTypes) {
  return detail::inferBooleanBinary(context, location, adaptor.getOperands(),
                                    inferredReturnTypes);
}

bool AndOp::isCompatibleReturnTypes(mlir::TypeRange lhs, mlir::TypeRange rhs) {
  return areCompatibleTypes(lhs, rhs);
}

mlir::OpFoldResult AndOp::fold(FoldAdaptor adaptor) {
  return foldBoolean(getType(), {adaptor.getLhs(), adaptor.getRhs()},
                     [](llvm::ArrayRef<bool> values) {
                       return values[0] && values[1];
                     });
}

mlir::LogicalResult
OrOp::inferReturnTypes(mlir::MLIRContext *context,
                       std::optional<mlir::Location> location, Adaptor adaptor,
                       llvm::SmallVectorImpl<mlir::Type> &inferredReturnTypes) {
  return detail::inferBooleanBinary(context, location, adaptor.getOperands(),
                                    inferredReturnTypes);
}

bool OrOp::isCompatibleReturnTypes(mlir::TypeRange lhs, mlir::TypeRange rhs) {
  return areCompatibleTypes(lhs, rhs);
}

mlir::OpFoldResult OrOp::fold(FoldAdaptor adaptor) {
  return foldBoolean(getType(), {adaptor.getLhs(), adaptor.getRhs()},
                     [](llvm::ArrayRef<bool> values) {
                       return values[0] || values[1];
                     });
}
} // namespace mlir::modelica

//===---------------------------------------------------------------------===//
// IfExprOp
//===---------------------------------------------------------------------===//

namespace {
/// Replace an if-expression having a constant condition with the content of
/// the selected region.
struct IfExprConstantConditionPattern
    : public mlir::OpRewritePattern<IfExprOp> {
  using mlir::OpRewritePattern<IfExprOp>::OpRewritePattern;

  mlir::LogicalResult
  matchAndRewrite(IfExprOp op, mlir::PatternRewriter &rewriter) const override {
    mlir::Attribute condition;

    if (!mlir::matchPattern(op.getCondition(), mlir::m_Constant(&condition))) {
      return mlir::failure();
    }

    auto conditionValue = getBooleanValue(condition);

    if (!conditionValue) {
      return mlir::failure();
    }

    mlir::Region &region =
        *conditionValue ? op.getThenRegion() : op.getElseRegion();

    mlir::Block *block = &region.front();
    auto yieldOp = mlir::cast<YieldOp>(block->getTerminator());
    mlir::Value yieldedValue = yieldOp.getValues()[0];

    // The yielded value may need an implicit conversion to the result type,
    // which can't be represented without the if-expression.
    if (yieldedValue.getType() != op.getType()) {
      return mlir::failure();
    }

    rewriter.inlineBlockBefore(block, op);
    rewriter.replaceOp(op, yieldedValue);
    rewriter.eraseOp(yieldOp);
    return mlir::success();
  }
};
} // namespace

namespace mlir::modelica {
mlir::LogicalResult IfExprOp::verify() {
  for (mlir::Region *region : getRegions()) {
    auto yieldOp = mlir::dyn_cast<YieldOp>(region->front().getTerminator());

    if (!yieldOp || yieldOp.getValues().size() != 1) {
      return emitOpError("regions must yield exactly one value");
    }

    mlir::Type yieldedType = yieldOp.getValues()[0].getType();

    if (!isCoercibleTo(yieldedType, getType())) {
      return emitOpError("yielded type ")
             << yieldedType << " is not compatible with the result type "
             << getType();
    }
  }

  return mlir::success();
}

void IfExprOp::getCanonicalizationPatterns(mlir::RewritePatternSet &patterns,
                                           mlir::MLIRContext *context) {
  patterns.add<IfExprConstantConditionPattern>(context);
}
} // namespace mlir::modelica

//===---------------------------------------------------------------------===//
// Array constructors
//===---------------------------------------------------------------------===//

namespace mlir::modelica {
mlir::LogicalResult RangeOp::inferReturnTypes(
    mlir::MLIRContext *context, std::optional<mlir::Location> location,
    Adaptor adaptor, llvm::SmallVectorImpl<mlir::Type> &inferredReturnTypes) {
  mlir::ValueRange operands = adaptor.getOperands();

  if (operands.size() != 2 && operands.size() != 3) {
    return mlir::emitOptionalError(
        location, "expected 2 or 3 operands, but got ", operands.size());
  }

  mlir::Type elementType;
  bool hasStep = operands.size() == 3;

  for (mlir::Value operand : operands) {
    mlir::Type type = operand.getType();

    if (!elementType) {
      elementType = type;
      continue;
    }

    elementType = combineElementTypes(elementType, type);

    if (!elementType) {
      return mlir::emitOptionalError(
          location, "range bounds and step have incompatible types");
    }
  }

  if (!isNumericType(elementType)) {
    if (!mlir::isa<BooleanType, EnumerationType>(elementType)) {
      return mlir::emitOptionalError(
          location,
          "range must be of Integer, Real, Boolean or "
          "enumeration type, but got ",
          elementType);
    }

    if (hasStep) {
      return mlir::emitOptionalError(
          location, "a step can be specified only for Integer and "
                    "Real ranges");
    }
  }

  // Compute the size of the range, if the operands are constant.
  int64_t size = mlir::ShapedType::kDynamic;
  llvm::SmallVector<mlir::Attribute, 3> constants;

  for (mlir::Value operand : operands) {
    mlir::Attribute attr;

    if (mlir::matchPattern(operand, mlir::m_Constant(&attr))) {
      constants.push_back(attr);
    }
  }

  if (constants.size() == operands.size()) {
    if (auto rangeSize = getRangeSize(constants[0], constants[1],
                                      hasStep ? constants[2] : nullptr)) {
      size = *rangeSize;
    }
  }

  inferredReturnTypes.push_back(
      mlir::RankedTensorType::get({size}, elementType));
  return mlir::success();
}

bool RangeOp::isCompatibleReturnTypes(mlir::TypeRange lhs,
                                      mlir::TypeRange rhs) {
  return areCompatibleTypes(lhs, rhs);
}

mlir::OpFoldResult RangeOp::fold(FoldAdaptor adaptor) {
  auto resultType = mlir::cast<mlir::RankedTensorType>(getType());

  if (!resultType.hasStaticShape() || !adaptor.getStart() ||
      !adaptor.getStop() || (getStep() && !adaptor.getStep())) {
    return {};
  }

  auto size = getRangeSize(adaptor.getStart(), adaptor.getStop(),
                           adaptor.getStep());

  if (!size || *size != resultType.getDimSize(0)) {
    return {};
  }

  mlir::Type elementType = resultType.getElementType();
  llvm::SmallVector<mlir::Attribute> elements;

  if (mlir::isa<IntegerType>(elementType)) {
    int64_t start = *getIntegerValue(adaptor.getStart());
    int64_t step = getStep() ? *getIntegerValue(adaptor.getStep()) : 1;

    for (int64_t i = 0; i < *size; ++i) {
      elements.push_back(IntegerAttr::get(getContext(), elementType,
                                          start + i * step,
                                          mlir::StringAttr()));
    }
  } else if (mlir::isa<RealType>(elementType)) {
    double start = *getRealValue(adaptor.getStart());
    double step = getStep() ? *getRealValue(adaptor.getStep()) : 1;

    for (int64_t i = 0; i < *size; ++i) {
      elements.push_back(
          getNumericAttr(elementType, start + static_cast<double>(i) * step));
    }
  } else if (mlir::isa<BooleanType>(elementType)) {
    bool start = *getBooleanValue(adaptor.getStart());

    for (int64_t i = 0; i < *size; ++i) {
      elements.push_back(
          BooleanAttr::get(getContext(), elementType, start || i > 0));
    }
  } else {
    // Enumeration ranges can't be folded, as the names of the literals are
    // not known.
    return {};
  }

  return ArrayValueAttr::get(getContext(), resultType, elements);
}

mlir::LogicalResult ArrayOp::inferReturnTypes(
    mlir::MLIRContext *context, std::optional<mlir::Location> location,
    Adaptor adaptor, llvm::SmallVectorImpl<mlir::Type> &inferredReturnTypes) {
  mlir::ValueRange operands = adaptor.getOperands();

  if (operands.empty()) {
    return mlir::emitOptionalError(
        location, "array constructor requires at least one element");
  }

  llvm::SmallVector<int64_t> shape(getShape(operands[0].getType()));
  mlir::Type elementType = mlir::getElementTypeOrSelf(operands[0].getType());

  for (mlir::Value operand : operands.drop_front()) {
    mlir::Type type = operand.getType();
    auto mergedShape = mergeShapes(shape, getShape(type));

    if (!mergedShape || isScalarType(type) != shape.empty()) {
      return mlir::emitOptionalError(location,
                                     "array elements must have the same shape");
    }

    shape = *mergedShape;
    elementType =
        combineElementTypes(elementType, mlir::getElementTypeOrSelf(type));

    if (!elementType) {
      return mlir::emitOptionalError(location,
                                     "array elements have incompatible types");
    }
  }

  shape.insert(shape.begin(), static_cast<int64_t>(operands.size()));
  inferredReturnTypes.push_back(
      mlir::RankedTensorType::get(shape, elementType));
  return mlir::success();
}

bool ArrayOp::isCompatibleReturnTypes(mlir::TypeRange lhs,
                                      mlir::TypeRange rhs) {
  return areCompatibleTypes(lhs, rhs);
}

mlir::OpFoldResult ArrayOp::fold(FoldAdaptor adaptor) {
  auto resultType = mlir::cast<mlir::RankedTensorType>(getType());

  if (!resultType.hasStaticShape()) {
    return {};
  }

  llvm::SmallVector<mlir::Attribute> elements;

  for (mlir::Attribute operand : adaptor.getValues()) {
    if (!operand) {
      return {};
    }

    for (mlir::Attribute element : getConstantElements(operand)) {
      mlir::Attribute converted =
          convertScalarAttr(element, resultType.getElementType());

      if (!converted) {
        return {};
      }

      elements.push_back(converted);
    }
  }

  if (static_cast<int64_t>(elements.size()) != resultType.getNumElements()) {
    return {};
  }

  return ArrayValueAttr::get(getContext(), resultType, elements);
}

mlir::LogicalResult PromoteOp::verify() {
  llvm::ArrayRef<int64_t> operandShape = getShape(getOperand().getType());
  int64_t rank = getRank();

  if (rank < static_cast<int64_t>(operandShape.size())) {
    return emitOpError("rank must be greater than or equal to the rank of "
                       "the operand");
  }

  llvm::SmallVector<int64_t> expectedShape(operandShape);
  expectedShape.resize(rank, 1);

  mlir::Type expectedType = getValueType(
      expectedShape, mlir::getElementTypeOrSelf(getOperand().getType()));

  if (!areCompatibleTypes(expectedType, getType())) {
    return emitOpError("expected result type ")
           << expectedType << ", but got " << getType();
  }

  return mlir::success();
}

mlir::LogicalResult CatOp::inferReturnTypes(
    mlir::MLIRContext *context, std::optional<mlir::Location> location,
    Adaptor adaptor, llvm::SmallVectorImpl<mlir::Type> &inferredReturnTypes) {
  mlir::ValueRange operands = adaptor.getOperands();

  if (operands.size() < 2) {
    return mlir::emitOptionalError(location,
                                   "concatenation requires at least one array");
  }

  mlir::ValueRange arrays = operands.drop_front();
  int64_t rank = getRank(arrays[0].getType());

  if (rank == 0) {
    return mlir::emitOptionalError(location,
                                   "concatenation requires array operands");
  }

  mlir::Type elementType = mlir::getElementTypeOrSelf(arrays[0].getType());

  for (mlir::Value array : arrays.drop_front()) {
    if (getRank(array.getType()) != rank) {
      return mlir::emitOptionalError(
          location, "concatenated arrays must have the same number "
                    "of dimensions");
    }

    elementType = combineElementTypes(
        elementType, mlir::getElementTypeOrSelf(array.getType()));

    if (!elementType) {
      return mlir::emitOptionalError(
          location, "concatenated arrays have incompatible types");
    }
  }

  std::optional<int64_t> dim = getConstantIntegerValue(operands[0]);

  if (!dim) {
    // The concatenated dimension is not known.
    inferredReturnTypes.push_back(mlir::RankedTensorType::get(
        llvm::SmallVector<int64_t>(rank, mlir::ShapedType::kDynamic),
        elementType));

    return mlir::success();
  }

  if (*dim < 0 || *dim >= rank) {
    return mlir::emitOptionalError(location, "concatenation dimension ", *dim,
                                   " is out of bounds for arrays of rank ",
                                   rank);
  }

  llvm::SmallVector<int64_t> shape(getShape(arrays[0].getType()));

  for (mlir::Value array : arrays.drop_front()) {
    llvm::ArrayRef<int64_t> arrayShape = getShape(array.getType());

    for (int64_t i = 0; i < rank; ++i) {
      if (i == *dim) {
        if (shape[i] == mlir::ShapedType::kDynamic ||
            arrayShape[i] == mlir::ShapedType::kDynamic) {
          shape[i] = mlir::ShapedType::kDynamic;
        } else {
          shape[i] += arrayShape[i];
        }
      } else {
        if (!areCompatibleDims(shape[i], arrayShape[i])) {
          return mlir::emitOptionalError(
              location, "concatenated arrays must have the same "
                        "sizes along non-concatenated dimensions");
        }

        shape[i] = mergeDims(shape[i], arrayShape[i]);
      }
    }
  }

  inferredReturnTypes.push_back(
      mlir::RankedTensorType::get(shape, elementType));
  return mlir::success();
}

bool CatOp::isCompatibleReturnTypes(mlir::TypeRange lhs, mlir::TypeRange rhs) {
  return areCompatibleTypes(lhs, rhs);
}

mlir::LogicalResult IdentityOp::inferReturnTypes(
    mlir::MLIRContext *context, std::optional<mlir::Location> location,
    Adaptor adaptor, llvm::SmallVectorImpl<mlir::Type> &inferredReturnTypes) {
  mlir::ValueRange operands = adaptor.getOperands();

  if (mlir::failed(checkNumOperands(location, operands, 1))) {
    return mlir::failure();
  }

  if (!mlir::isa<IntegerType>(operands[0].getType())) {
    return mlir::emitOptionalError(location,
                                   "the size must be an Integer scalar");
  }

  int64_t size = getDimFromValue(operands[0]);

  inferredReturnTypes.push_back(
      mlir::RankedTensorType::get({size, size}, IntegerType::get(context)));

  return mlir::success();
}

bool IdentityOp::isCompatibleReturnTypes(mlir::TypeRange lhs,
                                         mlir::TypeRange rhs) {
  return areCompatibleTypes(lhs, rhs);
}

mlir::LogicalResult DiagonalOp::inferReturnTypes(
    mlir::MLIRContext *context, std::optional<mlir::Location> location,
    Adaptor adaptor, llvm::SmallVectorImpl<mlir::Type> &inferredReturnTypes) {
  mlir::ValueRange operands = adaptor.getOperands();

  if (mlir::failed(checkNumOperands(location, operands, 1))) {
    return mlir::failure();
  }

  mlir::Type type = operands[0].getType();

  if (getRank(type) != 1 || !hasNumericElements(type)) {
    return mlir::emitOptionalError(
        location, "operand must be a numeric vector, but got ", type);
  }

  int64_t size = getShape(type)[0];

  inferredReturnTypes.push_back(mlir::RankedTensorType::get(
      {size, size}, mlir::getElementTypeOrSelf(type)));

  return mlir::success();
}

bool DiagonalOp::isCompatibleReturnTypes(mlir::TypeRange lhs,
                                         mlir::TypeRange rhs) {
  return areCompatibleTypes(lhs, rhs);
}

mlir::LogicalResult ZerosOp::inferReturnTypes(
    mlir::MLIRContext *context, std::optional<mlir::Location> location,
    Adaptor adaptor, llvm::SmallVectorImpl<mlir::Type> &inferredReturnTypes) {
  return detail::inferIntegerFill(context, location, adaptor.getOperands(),
                                  inferredReturnTypes);
}

bool ZerosOp::isCompatibleReturnTypes(mlir::TypeRange lhs,
                                      mlir::TypeRange rhs) {
  return areCompatibleTypes(lhs, rhs);
}

mlir::LogicalResult OnesOp::inferReturnTypes(
    mlir::MLIRContext *context, std::optional<mlir::Location> location,
    Adaptor adaptor, llvm::SmallVectorImpl<mlir::Type> &inferredReturnTypes) {
  return detail::inferIntegerFill(context, location, adaptor.getOperands(),
                                  inferredReturnTypes);
}

bool OnesOp::isCompatibleReturnTypes(mlir::TypeRange lhs, mlir::TypeRange rhs) {
  return areCompatibleTypes(lhs, rhs);
}

mlir::LogicalResult FillOp::inferReturnTypes(
    mlir::MLIRContext *context, std::optional<mlir::Location> location,
    Adaptor adaptor, llvm::SmallVectorImpl<mlir::Type> &inferredReturnTypes) {
  mlir::ValueRange operands = adaptor.getOperands();

  if (operands.size() < 2) {
    return mlir::emitOptionalError(location,
                                   "at least one dimension must be specified");
  }

  llvm::SmallVector<int64_t> shape;

  for (mlir::Value operand : operands.drop_front()) {
    if (!mlir::isa<IntegerType>(operand.getType())) {
      return mlir::emitOptionalError(location,
                                     "dimensions must be Integer scalars");
    }

    shape.push_back(getDimFromValue(operand));
  }

  mlir::Type valueType = operands[0].getType();
  llvm::append_range(shape, getShape(valueType));

  inferredReturnTypes.push_back(mlir::RankedTensorType::get(
      shape, mlir::getElementTypeOrSelf(valueType)));

  return mlir::success();
}

bool FillOp::isCompatibleReturnTypes(mlir::TypeRange lhs, mlir::TypeRange rhs) {
  return areCompatibleTypes(lhs, rhs);
}

mlir::LogicalResult LinspaceOp::inferReturnTypes(
    mlir::MLIRContext *context, std::optional<mlir::Location> location,
    Adaptor adaptor, llvm::SmallVectorImpl<mlir::Type> &inferredReturnTypes) {
  mlir::ValueRange operands = adaptor.getOperands();

  if (mlir::failed(checkNumOperands(location, operands, 3))) {
    return mlir::failure();
  }

  if (!isNumericType(operands[0].getType()) ||
      !isNumericType(operands[1].getType())) {
    return mlir::emitOptionalError(location,
                                   "the bounds must be numeric scalars");
  }

  inferredReturnTypes.push_back(mlir::RankedTensorType::get(
      {getDimFromValue(operands[2])}, RealType::get(context)));

  return mlir::success();
}

bool LinspaceOp::isCompatibleReturnTypes(mlir::TypeRange lhs,
                                         mlir::TypeRange rhs) {
  return areCompatibleTypes(lhs, rhs);
}
} // namespace mlir::modelica

//===---------------------------------------------------------------------===//
// Iterator-based expressions
//===---------------------------------------------------------------------===//

namespace mlir::modelica {
mlir::ParseResult ArrayForOp::parse(mlir::OpAsmParser &parser,
                                    mlir::OperationState &result) {
  return parseIterators(parser, result);
}

void ArrayForOp::print(mlir::OpAsmPrinter &printer) {
  printIterators(printer, getOperation(), getRanges(), getBody());
}

mlir::LogicalResult ArrayForOp::verify() {
  auto yieldedType = verifyIterators(getOperation(), getRanges(), getBody());

  if (mlir::failed(yieldedType)) {
    return mlir::failure();
  }

  // The last iterator varies along the outermost dimension.
  llvm::SmallVector<int64_t> expectedShape;

  for (mlir::Value range : llvm::reverse(getRanges())) {
    expectedShape.push_back(
        mlir::cast<mlir::RankedTensorType>(range.getType()).getDimSize(0));
  }

  llvm::append_range(expectedShape, getShape(*yieldedType));

  mlir::Type expectedType =
      getValueType(expectedShape, mlir::getElementTypeOrSelf(*yieldedType));

  if (!isCoercibleTo(expectedType, getType())) {
    return emitOpError("expected result type compatible with ")
           << expectedType << ", but got " << getType();
  }

  return mlir::success();
}

mlir::ParseResult ReductionOp::parse(mlir::OpAsmParser &parser,
                                     mlir::OperationState &result) {
  llvm::StringRef kindKeyword;
  llvm::SMLoc kindLoc = parser.getCurrentLocation();

  if (parser.parseKeyword(&kindKeyword)) {
    return mlir::failure();
  }

  auto kind = symbolizeReductionKind(kindKeyword);

  if (!kind) {
    return parser.emitError(kindLoc, "unknown reduction kind: ")
           << kindKeyword;
  }

  result.getOrAddProperties<Properties>().kind =
      ReductionKindAttr::get(parser.getContext(), *kind);

  return parseIterators(parser, result);
}

void ReductionOp::print(mlir::OpAsmPrinter &printer) {
  printer << " " << stringifyReductionKind(getKind());
  printIterators(printer, getOperation(), getRanges(), getBody(),
                 {getKindAttrName()});
}

/// Verify the type of the elements being reduced.
static mlir::LogicalResult verifyReducedType(mlir::Operation *op,
                                             ReductionKind kind,
                                             mlir::Type type) {
  mlir::Type elementType = mlir::getElementTypeOrSelf(type);
  bool isScalar = isScalarType(type);

  switch (kind) {
  case ReductionKind::sum:
    if (!isNumericType(elementType)) {
      return op->emitOpError("sum requires Integer or Real values, but got ")
             << type;
    }

    break;

  case ReductionKind::product:
    if (!isScalar || !isNumericType(elementType)) {
      return op->emitOpError("product requires scalar Integer or Real "
                             "values, but got ")
             << type;
    }

    break;

  case ReductionKind::min:
  case ReductionKind::max:
    if (!isScalar ||
        !mlir::isa<IntegerType, RealType, BooleanType, EnumerationType>(
            elementType)) {
      return op->emitOpError("min and max require scalar enumeration, "
                             "Boolean, Integer or Real values, but got ")
             << type;
    }

    break;
  }

  return mlir::success();
}

mlir::LogicalResult ReductionOp::verify() {
  auto yieldedType = verifyIterators(getOperation(), getRanges(), getBody());

  if (mlir::failed(yieldedType)) {
    return mlir::failure();
  }

  if (mlir::failed(verifyReducedType(getOperation(), getKind(), *yieldedType))) {
    return mlir::failure();
  }

  if (!isCoercibleTo(*yieldedType, getType())) {
    return emitOpError("expected result type compatible with ")
           << *yieldedType << ", but got " << getType();
  }

  return mlir::success();
}
} // namespace mlir::modelica

//===---------------------------------------------------------------------===//
// Array dimension and conversion functions
//===---------------------------------------------------------------------===//

namespace mlir::modelica {
mlir::LogicalResult NDimsOp::inferReturnTypes(
    mlir::MLIRContext *context, std::optional<mlir::Location> location,
    Adaptor adaptor, llvm::SmallVectorImpl<mlir::Type> &inferredReturnTypes) {
  mlir::ValueRange operands = adaptor.getOperands();

  if (mlir::failed(checkNumOperands(location, operands, 1))) {
    return mlir::failure();
  }

  inferredReturnTypes.push_back(IntegerType::get(context));
  return mlir::success();
}

bool NDimsOp::isCompatibleReturnTypes(mlir::TypeRange lhs,
                                      mlir::TypeRange rhs) {
  return areCompatibleTypes(lhs, rhs);
}

mlir::OpFoldResult NDimsOp::fold(FoldAdaptor adaptor) {
  return IntegerAttr::get(
      getContext(), getType(),
      static_cast<int64_t>(modelica::getShape(getOperand().getType()).size()),
      mlir::StringAttr());
}

mlir::LogicalResult SizeOp::inferReturnTypes(
    mlir::MLIRContext *context, std::optional<mlir::Location> location,
    Adaptor adaptor, llvm::SmallVectorImpl<mlir::Type> &inferredReturnTypes) {
  mlir::ValueRange operands = adaptor.getOperands();

  if (operands.size() != 1 && operands.size() != 2) {
    return mlir::emitOptionalError(
        location, "expected 1 or 2 operands, but got ", operands.size());
  }

  int64_t rank = getRank(operands[0].getType());

  if (operands.size() == 2) {
    if (auto dim = getConstantIntegerValue(operands[1]);
        dim && (*dim < 0 || *dim >= rank)) {
      return mlir::emitOptionalError(location, "dimension ", *dim,
                                     " is out of bounds for an array of rank ",
                                     rank);
    }

    inferredReturnTypes.push_back(IntegerType::get(context));
    return mlir::success();
  }

  inferredReturnTypes.push_back(
      mlir::RankedTensorType::get({rank}, IntegerType::get(context)));

  return mlir::success();
}

bool SizeOp::isCompatibleReturnTypes(mlir::TypeRange lhs, mlir::TypeRange rhs) {
  return areCompatibleTypes(lhs, rhs);
}

mlir::OpFoldResult SizeOp::fold(FoldAdaptor adaptor) {
  llvm::ArrayRef<int64_t> shape = modelica::getShape(getArray().getType());

  if (getDim()) {
    auto dim = getIntegerValue(adaptor.getDim());

    if (!dim || *dim < 0 || *dim >= static_cast<int64_t>(shape.size()) ||
        mlir::ShapedType::isDynamic(shape[*dim])) {
      return {};
    }

    return IntegerAttr::get(getContext(), getType(), shape[*dim],
                            mlir::StringAttr());
  }

  if (mlir::ShapedType::isDynamicShape(shape)) {
    return {};
  }

  auto resultType = mlir::cast<mlir::RankedTensorType>(getType());
  llvm::SmallVector<mlir::Attribute> elements;

  for (int64_t dim : shape) {
    elements.push_back(IntegerAttr::get(
        getContext(), resultType.getElementType(), dim, mlir::StringAttr()));
  }

  return ArrayValueAttr::get(getContext(), resultType, elements);
}

mlir::LogicalResult ScalarOp::inferReturnTypes(
    mlir::MLIRContext *context, std::optional<mlir::Location> location,
    Adaptor adaptor, llvm::SmallVectorImpl<mlir::Type> &inferredReturnTypes) {
  mlir::ValueRange operands = adaptor.getOperands();

  if (mlir::failed(checkNumOperands(location, operands, 1))) {
    return mlir::failure();
  }

  mlir::Type type = operands[0].getType();

  if (!mlir::isa<mlir::RankedTensorType>(type) ||
      llvm::any_of(getShape(type),
                   [](int64_t dim) { return !areCompatibleDims(dim, 1); })) {
    return mlir::emitOptionalError(
        location,
        "operand must be an array with all dimensions of "
        "size 1, but got ",
        type);
  }

  inferredReturnTypes.push_back(mlir::getElementTypeOrSelf(type));
  return mlir::success();
}

bool ScalarOp::isCompatibleReturnTypes(mlir::TypeRange lhs,
                                       mlir::TypeRange rhs) {
  return areCompatibleTypes(lhs, rhs);
}

mlir::OpFoldResult ScalarOp::fold(FoldAdaptor adaptor) {
  auto arrayAttr = mlir::dyn_cast_or_null<ArrayValueAttr>(adaptor.getOperand());

  if (!arrayAttr || arrayAttr.getElements().size() != 1) {
    return {};
  }

  return arrayAttr.getElements()[0];
}

mlir::LogicalResult VectorOp::inferReturnTypes(
    mlir::MLIRContext *context, std::optional<mlir::Location> location,
    Adaptor adaptor, llvm::SmallVectorImpl<mlir::Type> &inferredReturnTypes) {
  mlir::ValueRange operands = adaptor.getOperands();

  if (mlir::failed(checkNumOperands(location, operands, 1))) {
    return mlir::failure();
  }

  mlir::Type type = operands[0].getType();
  llvm::ArrayRef<int64_t> shape = getShape(type);

  if (llvm::count_if(shape, [](int64_t dim) { return dim > 1; }) > 1) {
    return mlir::emitOptionalError(
        location,
        "operand must have at most one dimension with "
        "size greater than 1, but got ",
        type);
  }

  int64_t size = 1;

  for (int64_t dim : shape) {
    if (dim == mlir::ShapedType::kDynamic) {
      size = mlir::ShapedType::kDynamic;
      break;
    }

    size *= dim;
  }

  inferredReturnTypes.push_back(
      mlir::RankedTensorType::get({size}, mlir::getElementTypeOrSelf(type)));

  return mlir::success();
}

bool VectorOp::isCompatibleReturnTypes(mlir::TypeRange lhs,
                                       mlir::TypeRange rhs) {
  return areCompatibleTypes(lhs, rhs);
}

mlir::LogicalResult MatrixOp::inferReturnTypes(
    mlir::MLIRContext *context, std::optional<mlir::Location> location,
    Adaptor adaptor, llvm::SmallVectorImpl<mlir::Type> &inferredReturnTypes) {
  mlir::ValueRange operands = adaptor.getOperands();

  if (mlir::failed(checkNumOperands(location, operands, 1))) {
    return mlir::failure();
  }

  mlir::Type type = operands[0].getType();
  llvm::SmallVector<int64_t> shape(getShape(type));

  for (size_t i = 2; i < shape.size(); ++i) {
    if (!areCompatibleDims(shape[i], 1)) {
      return mlir::emitOptionalError(
          location,
          "dimensions after the second one must have "
          "size 1, but got ",
          type);
    }
  }

  // Promote to two dimensions.
  shape.resize(std::max<size_t>(shape.size(), 2), 1);
  shape.resize(2);

  inferredReturnTypes.push_back(
      mlir::RankedTensorType::get(shape, mlir::getElementTypeOrSelf(type)));

  return mlir::success();
}

bool MatrixOp::isCompatibleReturnTypes(mlir::TypeRange lhs,
                                       mlir::TypeRange rhs) {
  return areCompatibleTypes(lhs, rhs);
}
} // namespace mlir::modelica

//===---------------------------------------------------------------------===//
// ArrayReduceOp
//===---------------------------------------------------------------------===//

namespace mlir::modelica {
mlir::LogicalResult ArrayReduceOp::inferReturnTypes(
    mlir::MLIRContext *context, std::optional<mlir::Location> location,
    Adaptor adaptor, llvm::SmallVectorImpl<mlir::Type> &inferredReturnTypes) {
  mlir::ValueRange operands = adaptor.getOperands();

  if (mlir::failed(checkNumOperands(location, operands, 1))) {
    return mlir::failure();
  }

  mlir::Type type = operands[0].getType();

  if (!mlir::isa<mlir::RankedTensorType>(type) ||
      !isSimpleType(mlir::getElementTypeOrSelf(type))) {
    return mlir::emitOptionalError(
        location, "operand must be an array of simple type, but got ", type);
  }

  inferredReturnTypes.push_back(mlir::getElementTypeOrSelf(type));
  return mlir::success();
}

bool ArrayReduceOp::isCompatibleReturnTypes(mlir::TypeRange lhs,
                                            mlir::TypeRange rhs) {
  return areCompatibleTypes(lhs, rhs);
}

mlir::LogicalResult ArrayReduceOp::verify() {
  return verifyReducedType(getOperation(), getKind(), getType());
}

mlir::OpFoldResult ArrayReduceOp::fold(FoldAdaptor adaptor) {
  auto arrayAttr = mlir::dyn_cast_or_null<ArrayValueAttr>(adaptor.getArray());

  if (!arrayAttr) {
    return {};
  }

  llvm::ArrayRef<mlir::Attribute> elements = arrayAttr.getElements();
  mlir::Type resultType = getType();

  if (llvm::any_of(elements, hasUnit)) {
    return {};
  }

  switch (getKind()) {
  case ReductionKind::sum:
  case ReductionKind::product: {
    bool isSum = getKind() == ReductionKind::sum;

    if (mlir::isa<IntegerType>(resultType)) {
      std::optional<int64_t> result = isSum ? 0 : 1;

      for (mlir::Attribute element : elements) {
        auto value = getIntegerValue(element);

        if (!value || !result) {
          return {};
        }

        result = isSum ? checkedAdd(*result, *value)
                       : checkedMul(*result, *value);
      }

      if (!result) {
        return {};
      }

      return IntegerAttr::get(getContext(), resultType, *result,
                              mlir::StringAttr());
    }

    double result = isSum ? 0 : 1;

    for (mlir::Attribute element : elements) {
      auto value = getRealValue(element);

      if (!value) {
        return {};
      }

      result = isSum ? result + *value : result * *value;
    }

    return getNumericAttr(resultType, result);
  }

  case ReductionKind::min:
  case ReductionKind::max: {
    // The result for empty arrays depends on the limits of the type, which
    // are left unspecified by the dialect.
    if (elements.empty()) {
      return {};
    }

    bool isMin = getKind() == ReductionKind::min;
    mlir::Attribute result = elements.front();

    for (mlir::Attribute element : elements.drop_front()) {
      auto comparison = compareScalars(element, result);

      if (!comparison) {
        return {};
      }

      if (isMin ? *comparison < 0 : *comparison > 0) {
        result = element;
      }
    }

    return result;
  }
  }

  return {};
}
} // namespace mlir::modelica

//===---------------------------------------------------------------------===//
// Matrix and vector algebra functions
//===---------------------------------------------------------------------===//

namespace mlir::modelica {
mlir::LogicalResult TransposeOp::inferReturnTypes(
    mlir::MLIRContext *context, std::optional<mlir::Location> location,
    Adaptor adaptor, llvm::SmallVectorImpl<mlir::Type> &inferredReturnTypes) {
  mlir::ValueRange operands = adaptor.getOperands();

  if (mlir::failed(checkNumOperands(location, operands, 1))) {
    return mlir::failure();
  }

  mlir::Type type = operands[0].getType();
  llvm::SmallVector<int64_t> shape(getShape(type));

  if (shape.size() < 2) {
    return mlir::emitOptionalError(
        location,
        "operand must have at least two dimensions, but "
        "got ",
        type);
  }

  std::swap(shape[0], shape[1]);

  inferredReturnTypes.push_back(
      mlir::RankedTensorType::get(shape, mlir::getElementTypeOrSelf(type)));

  return mlir::success();
}

bool TransposeOp::isCompatibleReturnTypes(mlir::TypeRange lhs,
                                          mlir::TypeRange rhs) {
  return areCompatibleTypes(lhs, rhs);
}

mlir::LogicalResult OuterProductOp::inferReturnTypes(
    mlir::MLIRContext *context, std::optional<mlir::Location> location,
    Adaptor adaptor, llvm::SmallVectorImpl<mlir::Type> &inferredReturnTypes) {
  mlir::ValueRange operands = adaptor.getOperands();

  if (mlir::failed(checkNumOperands(location, operands, 2))) {
    return mlir::failure();
  }

  mlir::Type lhs = operands[0].getType();
  mlir::Type rhs = operands[1].getType();

  if (getRank(lhs) != 1 || getRank(rhs) != 1 || !hasNumericElements(lhs) ||
      !hasNumericElements(rhs)) {
    return mlir::emitOptionalError(location,
                                   "operands must be numeric vectors, but got ",
                                   lhs, " and ", rhs);
  }

  inferredReturnTypes.push_back(mlir::RankedTensorType::get(
      {getShape(lhs)[0], getShape(rhs)[0]}, RealType::get(context)));

  return mlir::success();
}

bool OuterProductOp::isCompatibleReturnTypes(mlir::TypeRange lhs,
                                             mlir::TypeRange rhs) {
  return areCompatibleTypes(lhs, rhs);
}

mlir::LogicalResult SymmetricOp::inferReturnTypes(
    mlir::MLIRContext *context, std::optional<mlir::Location> location,
    Adaptor adaptor, llvm::SmallVectorImpl<mlir::Type> &inferredReturnTypes) {
  mlir::ValueRange operands = adaptor.getOperands();

  if (mlir::failed(checkNumOperands(location, operands, 1))) {
    return mlir::failure();
  }

  mlir::Type type = operands[0].getType();
  llvm::ArrayRef<int64_t> shape = getShape(type);

  if (shape.size() != 2 || !areCompatibleDims(shape[0], shape[1]) ||
      !hasNumericElements(type)) {
    return mlir::emitOptionalError(
        location, "operand must be a square numeric matrix, but got ", type);
  }

  int64_t size = mergeDims(shape[0], shape[1]);

  inferredReturnTypes.push_back(
      mlir::RankedTensorType::get({size, size}, RealType::get(context)));

  return mlir::success();
}

bool SymmetricOp::isCompatibleReturnTypes(mlir::TypeRange lhs,
                                          mlir::TypeRange rhs) {
  return areCompatibleTypes(lhs, rhs);
}

/// Check that the type is a numeric vector of size 3.
static bool isThreeVector(mlir::Type type) {
  return getRank(type) == 1 && areCompatibleDims(getShape(type)[0], 3) &&
         hasNumericElements(type);
}

mlir::LogicalResult CrossOp::inferReturnTypes(
    mlir::MLIRContext *context, std::optional<mlir::Location> location,
    Adaptor adaptor, llvm::SmallVectorImpl<mlir::Type> &inferredReturnTypes) {
  mlir::ValueRange operands = adaptor.getOperands();

  if (mlir::failed(checkNumOperands(location, operands, 2))) {
    return mlir::failure();
  }

  if (!isThreeVector(operands[0].getType()) ||
      !isThreeVector(operands[1].getType())) {
    return mlir::emitOptionalError(
        location, "operands must be numeric vectors of size 3");
  }

  inferredReturnTypes.push_back(
      mlir::RankedTensorType::get({3}, RealType::get(context)));
  return mlir::success();
}

bool CrossOp::isCompatibleReturnTypes(mlir::TypeRange lhs,
                                      mlir::TypeRange rhs) {
  return areCompatibleTypes(lhs, rhs);
}

mlir::LogicalResult SkewOp::inferReturnTypes(
    mlir::MLIRContext *context, std::optional<mlir::Location> location,
    Adaptor adaptor, llvm::SmallVectorImpl<mlir::Type> &inferredReturnTypes) {
  mlir::ValueRange operands = adaptor.getOperands();

  if (mlir::failed(checkNumOperands(location, operands, 1))) {
    return mlir::failure();
  }

  if (!isThreeVector(operands[0].getType())) {
    return mlir::emitOptionalError(
        location, "operand must be a numeric vector of size 3");
  }

  inferredReturnTypes.push_back(
      mlir::RankedTensorType::get({3, 3}, RealType::get(context)));

  return mlir::success();
}

bool SkewOp::isCompatibleReturnTypes(mlir::TypeRange lhs, mlir::TypeRange rhs) {
  return areCompatibleTypes(lhs, rhs);
}
} // namespace mlir::modelica

//===---------------------------------------------------------------------===//
// Numeric functions and conversion operators
//===---------------------------------------------------------------------===//

namespace mlir::modelica {
mlir::LogicalResult AbsOp::inferReturnTypes(
    mlir::MLIRContext *context, std::optional<mlir::Location> location,
    Adaptor adaptor, llvm::SmallVectorImpl<mlir::Type> &inferredReturnTypes) {
  return detail::inferNumericUnary(context, location, adaptor.getOperands(),
                                   inferredReturnTypes);
}

bool AbsOp::isCompatibleReturnTypes(mlir::TypeRange lhs, mlir::TypeRange rhs) {
  return areCompatibleTypes(lhs, rhs);
}

mlir::OpFoldResult AbsOp::fold(FoldAdaptor adaptor) {
  return foldNumericUnary(
      getType(), adaptor.getOperand(),
      [](double x) -> std::optional<double> { return std::abs(x); },
      [](int64_t x) -> std::optional<int64_t> {
        if (x == std::numeric_limits<int64_t>::min()) {
          return std::nullopt;
        }

        return x < 0 ? -x : x;
      });
}

mlir::LogicalResult SignOp::inferReturnTypes(
    mlir::MLIRContext *context, std::optional<mlir::Location> location,
    Adaptor adaptor, llvm::SmallVectorImpl<mlir::Type> &inferredReturnTypes) {
  return detail::inferNumericToInteger(context, location, adaptor.getOperands(),
                                       inferredReturnTypes);
}

bool SignOp::isCompatibleReturnTypes(mlir::TypeRange lhs, mlir::TypeRange rhs) {
  return areCompatibleTypes(lhs, rhs);
}

mlir::OpFoldResult SignOp::fold(FoldAdaptor adaptor) {
  return foldNumericUnary(getType(), adaptor.getOperand(),
                          [](double x) -> std::optional<double> {
                            return (x > 0) - (x < 0);
                          });
}

mlir::LogicalResult SqrtOp::inferReturnTypes(
    mlir::MLIRContext *context, std::optional<mlir::Location> location,
    Adaptor adaptor, llvm::SmallVectorImpl<mlir::Type> &inferredReturnTypes) {
  return detail::inferNumericToReal(context, location, adaptor.getOperands(),
                                    inferredReturnTypes);
}

bool SqrtOp::isCompatibleReturnTypes(mlir::TypeRange lhs, mlir::TypeRange rhs) {
  return areCompatibleTypes(lhs, rhs);
}

mlir::OpFoldResult SqrtOp::fold(FoldAdaptor adaptor) {
  return foldNumericUnary(getType(), adaptor.getOperand(),
                          [](double x) -> std::optional<double> {
                            if (x < 0) {
                              return std::nullopt;
                            }

                            return std::sqrt(x);
                          });
}

mlir::LogicalResult NthRootOp::inferReturnTypes(
    mlir::MLIRContext *context, std::optional<mlir::Location> location,
    Adaptor adaptor, llvm::SmallVectorImpl<mlir::Type> &inferredReturnTypes) {
  mlir::ValueRange operands = adaptor.getOperands();

  if (mlir::failed(checkNumOperands(location, operands, 2))) {
    return mlir::failure();
  }

  return inferNumericMap(location, operands.take_front(),
                         RealType::get(context), inferredReturnTypes);
}

bool NthRootOp::isCompatibleReturnTypes(mlir::TypeRange lhs,
                                        mlir::TypeRange rhs) {
  return areCompatibleTypes(lhs, rhs);
}

mlir::OpFoldResult NthRootOp::fold(FoldAdaptor adaptor) {
  auto n = getIntegerValue(adaptor.getN());

  if (!n || *n <= 0) {
    return {};
  }

  return foldNumericUnary(getType(), adaptor.getOperand(),
                          [&](double x) -> std::optional<double> {
                            bool isEven = *n % 2 == 0;

                            if (isEven && x < 0) {
                              return std::nullopt;
                            }

                            double root = std::pow(
                                std::abs(x), 1.0 / static_cast<double>(*n));

                            return x < 0 ? -root : root;
                          });
}

mlir::LogicalResult EnumToIntegerOp::inferReturnTypes(
    mlir::MLIRContext *context, std::optional<mlir::Location> location,
    Adaptor adaptor, llvm::SmallVectorImpl<mlir::Type> &inferredReturnTypes) {
  mlir::ValueRange operands = adaptor.getOperands();

  if (mlir::failed(checkNumOperands(location, operands, 1))) {
    return mlir::failure();
  }

  mlir::Type type = operands[0].getType();

  if (!mlir::isa<EnumerationType>(mlir::getElementTypeOrSelf(type))) {
    return mlir::emitOptionalError(
        location, "operand must be an enumeration, but got ", type);
  }

  inferredReturnTypes.push_back(
      getValueType(getShape(type), IntegerType::get(context)));
  return mlir::success();
}

bool EnumToIntegerOp::isCompatibleReturnTypes(mlir::TypeRange lhs,
                                              mlir::TypeRange rhs) {
  return areCompatibleTypes(lhs, rhs);
}

mlir::OpFoldResult EnumToIntegerOp::fold(FoldAdaptor adaptor) {
  return foldElementwise(
      getType(), adaptor.getOperand(),
      [](mlir::Type elementType,
         llvm::ArrayRef<mlir::Attribute> operands) -> mlir::Attribute {
        if (auto literal = mlir::dyn_cast<EnumLiteralAttr>(operands[0])) {
          return IntegerAttr::get(elementType.getContext(), elementType,
                                  literal.getOrdinal(), mlir::StringAttr());
        }

        return {};
      });
}

mlir::LogicalResult IntegerToEnumOp::verify() {
  mlir::Type operandType = getOperand().getType();
  mlir::Type resultType = getType();

  if (!mlir::isa<IntegerType>(mlir::getElementTypeOrSelf(operandType))) {
    return emitOpError("operand must be Integer, but got ") << operandType;
  }

  auto enumType =
      mlir::dyn_cast<EnumerationType>(mlir::getElementTypeOrSelf(resultType));

  if (!enumType) {
    return emitOpError("result must be an enumeration, but got ")
           << resultType;
  }

  if (!areCompatibleTypes(getValueType(modelica::getShape(operandType), enumType),
                          resultType)) {
    return emitOpError("result shape doesn't match the operand shape");
  }

  return mlir::success();
}

mlir::LogicalResult ToStringOp::verify() {
  mlir::Type valueType = getValue().getType();

  if (!mlir::isa<BooleanType, IntegerType, RealType, EnumerationType>(
          valueType)) {
    return emitOpError("value must be a Boolean, Integer, Real or "
                       "enumeration scalar, but got ")
           << valueType;
  }

  if (getFormat() &&
      (getMinimumLength() || getLeftJustified() || getSignificantDigits())) {
    return emitOpError("format can't be combined with the other options");
  }

  if (getSignificantDigits() && !mlir::isa<RealType>(valueType)) {
    return emitOpError("significantDigits is allowed only for Real values");
  }

  if (getFormat() && !mlir::isa<IntegerType, RealType>(valueType)) {
    return emitOpError("format is allowed only for Integer and Real values");
  }

  return mlir::success();
}
} // namespace mlir::modelica

//===---------------------------------------------------------------------===//
// Event-triggering mathematical functions
//===---------------------------------------------------------------------===//

namespace mlir::modelica {
mlir::LogicalResult DivTruncOp::inferReturnTypes(
    mlir::MLIRContext *context, std::optional<mlir::Location> location,
    Adaptor adaptor, llvm::SmallVectorImpl<mlir::Type> &inferredReturnTypes) {
  return detail::inferNumericBroadcast(context, location, adaptor.getOperands(),
                                       inferredReturnTypes);
}

bool DivTruncOp::isCompatibleReturnTypes(mlir::TypeRange lhs,
                                         mlir::TypeRange rhs) {
  return areCompatibleTypes(lhs, rhs);
}

mlir::OpFoldResult DivTruncOp::fold(FoldAdaptor adaptor) {
  return foldNumericElementwise(
      getType(), adaptor.getLhs(), adaptor.getRhs(),
      [](int64_t x, int64_t y) -> std::optional<int64_t> {
        if (y == 0 || (x == std::numeric_limits<int64_t>::min() && y == -1)) {
          return std::nullopt;
        }

        return x / y;
      },
      [](double x, double y) -> std::optional<double> {
        if (y == 0) {
          return std::nullopt;
        }

        return std::trunc(x / y);
      });
}

mlir::LogicalResult ModOp::inferReturnTypes(
    mlir::MLIRContext *context, std::optional<mlir::Location> location,
    Adaptor adaptor, llvm::SmallVectorImpl<mlir::Type> &inferredReturnTypes) {
  return detail::inferNumericBroadcast(context, location, adaptor.getOperands(),
                                       inferredReturnTypes);
}

bool ModOp::isCompatibleReturnTypes(mlir::TypeRange lhs, mlir::TypeRange rhs) {
  return areCompatibleTypes(lhs, rhs);
}

mlir::OpFoldResult ModOp::fold(FoldAdaptor adaptor) {
  return foldNumericElementwise(
      getType(), adaptor.getLhs(), adaptor.getRhs(),
      [](int64_t x, int64_t y) -> std::optional<int64_t> {
        if (y == 0 || (x == std::numeric_limits<int64_t>::min() && y == -1)) {
          return std::nullopt;
        }

        int64_t result = x % y;

        if (result != 0 && ((result < 0) != (y < 0))) {
          result += y;
        }

        return result;
      },
      [](double x, double y) -> std::optional<double> {
        if (y == 0) {
          return std::nullopt;
        }

        return x - std::floor(x / y) * y;
      });
}

mlir::LogicalResult RemOp::inferReturnTypes(
    mlir::MLIRContext *context, std::optional<mlir::Location> location,
    Adaptor adaptor, llvm::SmallVectorImpl<mlir::Type> &inferredReturnTypes) {
  return detail::inferNumericBroadcast(context, location, adaptor.getOperands(),
                                       inferredReturnTypes);
}

bool RemOp::isCompatibleReturnTypes(mlir::TypeRange lhs, mlir::TypeRange rhs) {
  return areCompatibleTypes(lhs, rhs);
}

mlir::OpFoldResult RemOp::fold(FoldAdaptor adaptor) {
  return foldNumericElementwise(
      getType(), adaptor.getLhs(), adaptor.getRhs(),
      [](int64_t x, int64_t y) -> std::optional<int64_t> {
        if (y == 0 || (x == std::numeric_limits<int64_t>::min() && y == -1)) {
          return std::nullopt;
        }

        return x % y;
      },
      [](double x, double y) -> std::optional<double> {
        if (y == 0) {
          return std::nullopt;
        }

        return std::fmod(x, y);
      });
}

mlir::LogicalResult CeilOp::inferReturnTypes(
    mlir::MLIRContext *context, std::optional<mlir::Location> location,
    Adaptor adaptor, llvm::SmallVectorImpl<mlir::Type> &inferredReturnTypes) {
  return detail::inferNumericToReal(context, location, adaptor.getOperands(),
                                    inferredReturnTypes);
}

bool CeilOp::isCompatibleReturnTypes(mlir::TypeRange lhs, mlir::TypeRange rhs) {
  return areCompatibleTypes(lhs, rhs);
}

mlir::OpFoldResult CeilOp::fold(FoldAdaptor adaptor) {
  return foldNumericUnary(
      getType(), adaptor.getOperand(),
      [](double x) -> std::optional<double> { return std::ceil(x); });
}

mlir::LogicalResult FloorOp::inferReturnTypes(
    mlir::MLIRContext *context, std::optional<mlir::Location> location,
    Adaptor adaptor, llvm::SmallVectorImpl<mlir::Type> &inferredReturnTypes) {
  return detail::inferNumericToReal(context, location, adaptor.getOperands(),
                                    inferredReturnTypes);
}

bool FloorOp::isCompatibleReturnTypes(mlir::TypeRange lhs,
                                      mlir::TypeRange rhs) {
  return areCompatibleTypes(lhs, rhs);
}

mlir::OpFoldResult FloorOp::fold(FoldAdaptor adaptor) {
  return foldNumericUnary(
      getType(), adaptor.getOperand(),
      [](double x) -> std::optional<double> { return std::floor(x); });
}

mlir::LogicalResult IntegerOp::inferReturnTypes(
    mlir::MLIRContext *context, std::optional<mlir::Location> location,
    Adaptor adaptor, llvm::SmallVectorImpl<mlir::Type> &inferredReturnTypes) {
  return detail::inferNumericToInteger(context, location, adaptor.getOperands(),
                                       inferredReturnTypes);
}

bool IntegerOp::isCompatibleReturnTypes(mlir::TypeRange lhs,
                                        mlir::TypeRange rhs) {
  return areCompatibleTypes(lhs, rhs);
}

mlir::OpFoldResult IntegerOp::fold(FoldAdaptor adaptor) {
  return foldNumericUnary(
      getType(), adaptor.getOperand(),
      [](double x) -> std::optional<double> { return std::floor(x); },
      [](int64_t x) -> std::optional<int64_t> { return x; });
}

mlir::LogicalResult DelayOp::inferReturnTypes(
    mlir::MLIRContext *context, std::optional<mlir::Location> location,
    Adaptor adaptor, llvm::SmallVectorImpl<mlir::Type> &inferredReturnTypes) {
  mlir::ValueRange operands = adaptor.getOperands();

  if (operands.size() != 2 && operands.size() != 3) {
    return mlir::emitOptionalError(
        location, "expected 2 or 3 operands, but got ", operands.size());
  }

  for (mlir::Value operand : operands.drop_front()) {
    if (!isNumericType(operand.getType())) {
      return mlir::emitOptionalError(location,
                                     "delay times must be numeric scalars");
    }
  }

  return inferNumericMap(location, operands.take_front(), nullptr,
                         inferredReturnTypes);
}

bool DelayOp::isCompatibleReturnTypes(mlir::TypeRange lhs,
                                      mlir::TypeRange rhs) {
  return areCompatibleTypes(lhs, rhs);
}
} // namespace mlir::modelica

//===---------------------------------------------------------------------===//
// Elementary mathematical functions
//===---------------------------------------------------------------------===//

namespace {
/// Fold an elementary mathematical function, given its domain.
mlir::OpFoldResult
foldElementary(mlir::Type resultType, mlir::Attribute operand,
               double (*fn)(double),
               llvm::function_ref<bool(double)> domain = nullptr) {
  return foldNumericUnary(resultType, operand,
                          [&](double x) -> std::optional<double> {
                            if (domain && !domain(x)) {
                              return std::nullopt;
                            }

                            return fn(x);
                          });
}

bool isInUnitInterval(double x) { return x >= -1 && x <= 1; }

bool isPositive(double x) { return x > 0; }
} // namespace

namespace mlir::modelica {
mlir::LogicalResult SinOp::inferReturnTypes(
    mlir::MLIRContext *context, std::optional<mlir::Location> location,
    Adaptor adaptor, llvm::SmallVectorImpl<mlir::Type> &inferredReturnTypes) {
  return detail::inferNumericToReal(context, location, adaptor.getOperands(),
                                    inferredReturnTypes);
}

bool SinOp::isCompatibleReturnTypes(mlir::TypeRange lhs, mlir::TypeRange rhs) {
  return areCompatibleTypes(lhs, rhs);
}

mlir::OpFoldResult SinOp::fold(FoldAdaptor adaptor) {
  return foldElementary(getType(), adaptor.getOperand(), std::sin);
}

mlir::LogicalResult CosOp::inferReturnTypes(
    mlir::MLIRContext *context, std::optional<mlir::Location> location,
    Adaptor adaptor, llvm::SmallVectorImpl<mlir::Type> &inferredReturnTypes) {
  return detail::inferNumericToReal(context, location, adaptor.getOperands(),
                                    inferredReturnTypes);
}

bool CosOp::isCompatibleReturnTypes(mlir::TypeRange lhs, mlir::TypeRange rhs) {
  return areCompatibleTypes(lhs, rhs);
}

mlir::OpFoldResult CosOp::fold(FoldAdaptor adaptor) {
  return foldElementary(getType(), adaptor.getOperand(), std::cos);
}

mlir::LogicalResult TanOp::inferReturnTypes(
    mlir::MLIRContext *context, std::optional<mlir::Location> location,
    Adaptor adaptor, llvm::SmallVectorImpl<mlir::Type> &inferredReturnTypes) {
  return detail::inferNumericToReal(context, location, adaptor.getOperands(),
                                    inferredReturnTypes);
}

bool TanOp::isCompatibleReturnTypes(mlir::TypeRange lhs, mlir::TypeRange rhs) {
  return areCompatibleTypes(lhs, rhs);
}

mlir::OpFoldResult TanOp::fold(FoldAdaptor adaptor) {
  return foldElementary(getType(), adaptor.getOperand(), std::tan);
}

mlir::LogicalResult AsinOp::inferReturnTypes(
    mlir::MLIRContext *context, std::optional<mlir::Location> location,
    Adaptor adaptor, llvm::SmallVectorImpl<mlir::Type> &inferredReturnTypes) {
  return detail::inferNumericToReal(context, location, adaptor.getOperands(),
                                    inferredReturnTypes);
}

bool AsinOp::isCompatibleReturnTypes(mlir::TypeRange lhs, mlir::TypeRange rhs) {
  return areCompatibleTypes(lhs, rhs);
}

mlir::OpFoldResult AsinOp::fold(FoldAdaptor adaptor) {
  return foldElementary(getType(), adaptor.getOperand(), std::asin,
                        isInUnitInterval);
}

mlir::LogicalResult AcosOp::inferReturnTypes(
    mlir::MLIRContext *context, std::optional<mlir::Location> location,
    Adaptor adaptor, llvm::SmallVectorImpl<mlir::Type> &inferredReturnTypes) {
  return detail::inferNumericToReal(context, location, adaptor.getOperands(),
                                    inferredReturnTypes);
}

bool AcosOp::isCompatibleReturnTypes(mlir::TypeRange lhs, mlir::TypeRange rhs) {
  return areCompatibleTypes(lhs, rhs);
}

mlir::OpFoldResult AcosOp::fold(FoldAdaptor adaptor) {
  return foldElementary(getType(), adaptor.getOperand(), std::acos,
                        isInUnitInterval);
}

mlir::LogicalResult AtanOp::inferReturnTypes(
    mlir::MLIRContext *context, std::optional<mlir::Location> location,
    Adaptor adaptor, llvm::SmallVectorImpl<mlir::Type> &inferredReturnTypes) {
  return detail::inferNumericToReal(context, location, adaptor.getOperands(),
                                    inferredReturnTypes);
}

bool AtanOp::isCompatibleReturnTypes(mlir::TypeRange lhs, mlir::TypeRange rhs) {
  return areCompatibleTypes(lhs, rhs);
}

mlir::OpFoldResult AtanOp::fold(FoldAdaptor adaptor) {
  return foldElementary(getType(), adaptor.getOperand(), std::atan);
}

mlir::LogicalResult SinhOp::inferReturnTypes(
    mlir::MLIRContext *context, std::optional<mlir::Location> location,
    Adaptor adaptor, llvm::SmallVectorImpl<mlir::Type> &inferredReturnTypes) {
  return detail::inferNumericToReal(context, location, adaptor.getOperands(),
                                    inferredReturnTypes);
}

bool SinhOp::isCompatibleReturnTypes(mlir::TypeRange lhs, mlir::TypeRange rhs) {
  return areCompatibleTypes(lhs, rhs);
}

mlir::OpFoldResult SinhOp::fold(FoldAdaptor adaptor) {
  return foldElementary(getType(), adaptor.getOperand(), std::sinh);
}

mlir::LogicalResult CoshOp::inferReturnTypes(
    mlir::MLIRContext *context, std::optional<mlir::Location> location,
    Adaptor adaptor, llvm::SmallVectorImpl<mlir::Type> &inferredReturnTypes) {
  return detail::inferNumericToReal(context, location, adaptor.getOperands(),
                                    inferredReturnTypes);
}

bool CoshOp::isCompatibleReturnTypes(mlir::TypeRange lhs, mlir::TypeRange rhs) {
  return areCompatibleTypes(lhs, rhs);
}

mlir::OpFoldResult CoshOp::fold(FoldAdaptor adaptor) {
  return foldElementary(getType(), adaptor.getOperand(), std::cosh);
}

mlir::LogicalResult TanhOp::inferReturnTypes(
    mlir::MLIRContext *context, std::optional<mlir::Location> location,
    Adaptor adaptor, llvm::SmallVectorImpl<mlir::Type> &inferredReturnTypes) {
  return detail::inferNumericToReal(context, location, adaptor.getOperands(),
                                    inferredReturnTypes);
}

bool TanhOp::isCompatibleReturnTypes(mlir::TypeRange lhs, mlir::TypeRange rhs) {
  return areCompatibleTypes(lhs, rhs);
}

mlir::OpFoldResult TanhOp::fold(FoldAdaptor adaptor) {
  return foldElementary(getType(), adaptor.getOperand(), std::tanh);
}

mlir::LogicalResult ExpOp::inferReturnTypes(
    mlir::MLIRContext *context, std::optional<mlir::Location> location,
    Adaptor adaptor, llvm::SmallVectorImpl<mlir::Type> &inferredReturnTypes) {
  return detail::inferNumericToReal(context, location, adaptor.getOperands(),
                                    inferredReturnTypes);
}

bool ExpOp::isCompatibleReturnTypes(mlir::TypeRange lhs, mlir::TypeRange rhs) {
  return areCompatibleTypes(lhs, rhs);
}

mlir::OpFoldResult ExpOp::fold(FoldAdaptor adaptor) {
  return foldElementary(getType(), adaptor.getOperand(), std::exp);
}

mlir::LogicalResult LogOp::inferReturnTypes(
    mlir::MLIRContext *context, std::optional<mlir::Location> location,
    Adaptor adaptor, llvm::SmallVectorImpl<mlir::Type> &inferredReturnTypes) {
  return detail::inferNumericToReal(context, location, adaptor.getOperands(),
                                    inferredReturnTypes);
}

bool LogOp::isCompatibleReturnTypes(mlir::TypeRange lhs, mlir::TypeRange rhs) {
  return areCompatibleTypes(lhs, rhs);
}

mlir::OpFoldResult LogOp::fold(FoldAdaptor adaptor) {
  return foldElementary(getType(), adaptor.getOperand(), std::log,
                        isPositive);
}

mlir::LogicalResult Log10Op::inferReturnTypes(
    mlir::MLIRContext *context, std::optional<mlir::Location> location,
    Adaptor adaptor, llvm::SmallVectorImpl<mlir::Type> &inferredReturnTypes) {
  return detail::inferNumericToReal(context, location, adaptor.getOperands(),
                                    inferredReturnTypes);
}

bool Log10Op::isCompatibleReturnTypes(mlir::TypeRange lhs,
                                      mlir::TypeRange rhs) {
  return areCompatibleTypes(lhs, rhs);
}

mlir::OpFoldResult Log10Op::fold(FoldAdaptor adaptor) {
  return foldElementary(getType(), adaptor.getOperand(), std::log10,
                        isPositive);
}

mlir::LogicalResult Atan2Op::inferReturnTypes(
    mlir::MLIRContext *context, std::optional<mlir::Location> location,
    Adaptor adaptor, llvm::SmallVectorImpl<mlir::Type> &inferredReturnTypes) {
  return detail::inferRealBroadcast(context, location, adaptor.getOperands(),
                                    inferredReturnTypes);
}

bool Atan2Op::isCompatibleReturnTypes(mlir::TypeRange lhs,
                                      mlir::TypeRange rhs) {
  return areCompatibleTypes(lhs, rhs);
}

mlir::OpFoldResult Atan2Op::fold(FoldAdaptor adaptor) {
  return foldNumericElementwise(
      getType(), adaptor.getLhs(), adaptor.getRhs(), noInteger,
      [](double y, double x) -> std::optional<double> {
        return std::atan2(y, x);
      });
}
} // namespace mlir::modelica

//===---------------------------------------------------------------------===//
// Derivative and special purpose operators
//===---------------------------------------------------------------------===//

namespace mlir::modelica {
mlir::LogicalResult DerOp::inferReturnTypes(
    mlir::MLIRContext *context, std::optional<mlir::Location> location,
    Adaptor adaptor, llvm::SmallVectorImpl<mlir::Type> &inferredReturnTypes) {
  mlir::ValueRange operands = adaptor.getOperands();

  if (mlir::failed(checkNumOperands(location, operands, 1))) {
    return mlir::failure();
  }

  mlir::Type type = operands[0].getType();

  if (!mlir::isa<RealType>(mlir::getElementTypeOrSelf(type))) {
    return mlir::emitOptionalError(location, "operand must be Real, but got ",
                                   type);
  }

  inferredReturnTypes.push_back(type);
  return mlir::success();
}

bool DerOp::isCompatibleReturnTypes(mlir::TypeRange lhs, mlir::TypeRange rhs) {
  return areCompatibleTypes(lhs, rhs);
}

mlir::LogicalResult HomotopyOp::inferReturnTypes(
    mlir::MLIRContext *context, std::optional<mlir::Location> location,
    Adaptor adaptor, llvm::SmallVectorImpl<mlir::Type> &inferredReturnTypes) {
  mlir::ValueRange operands = adaptor.getOperands();

  return inferNumericElementwise(location, operands, false,
                                 RealType::get(context), inferredReturnTypes);
}

bool HomotopyOp::isCompatibleReturnTypes(mlir::TypeRange lhs,
                                         mlir::TypeRange rhs) {
  return areCompatibleTypes(lhs, rhs);
}

mlir::LogicalResult SemiLinearOp::inferReturnTypes(
    mlir::MLIRContext *context, std::optional<mlir::Location> location,
    Adaptor adaptor, llvm::SmallVectorImpl<mlir::Type> &inferredReturnTypes) {
  mlir::ValueRange operands = adaptor.getOperands();

  if (mlir::failed(checkNumOperands(location, operands, 3))) {
    return mlir::failure();
  }

  for (mlir::Value operand : operands) {
    if (!hasNumericElements(operand.getType())) {
      return mlir::emitOptionalError(location, "operands must be numeric");
    }
  }

  auto shape = getVectorizedShape(location, operands.getTypes());

  if (mlir::failed(shape)) {
    return mlir::failure();
  }

  inferredReturnTypes.push_back(getValueType(*shape, RealType::get(context)));
  return mlir::success();
}

bool SemiLinearOp::isCompatibleReturnTypes(mlir::TypeRange lhs,
                                           mlir::TypeRange rhs) {
  return areCompatibleTypes(lhs, rhs);
}
} // namespace mlir::modelica

//===---------------------------------------------------------------------===//
// Event-related operators
//===---------------------------------------------------------------------===//

namespace mlir::modelica {
mlir::LogicalResult TimeOp::inferReturnTypes(
    mlir::MLIRContext *context, std::optional<mlir::Location> location,
    Adaptor adaptor, llvm::SmallVectorImpl<mlir::Type> &inferredReturnTypes) {
  mlir::ValueRange operands = adaptor.getOperands();

  if (mlir::failed(checkNumOperands(location, operands, 0))) {
    return mlir::failure();
  }

  inferredReturnTypes.push_back(RealType::get(context));
  return mlir::success();
}

bool TimeOp::isCompatibleReturnTypes(mlir::TypeRange lhs, mlir::TypeRange rhs) {
  return areCompatibleTypes(lhs, rhs);
}

mlir::LogicalResult InitialOp::inferReturnTypes(
    mlir::MLIRContext *context, std::optional<mlir::Location> location,
    Adaptor adaptor, llvm::SmallVectorImpl<mlir::Type> &inferredReturnTypes) {
  return detail::inferBooleanNullary(context, location, adaptor.getOperands(),
                                     inferredReturnTypes);
}

bool InitialOp::isCompatibleReturnTypes(mlir::TypeRange lhs,
                                        mlir::TypeRange rhs) {
  return areCompatibleTypes(lhs, rhs);
}

mlir::LogicalResult TerminalOp::inferReturnTypes(
    mlir::MLIRContext *context, std::optional<mlir::Location> location,
    Adaptor adaptor, llvm::SmallVectorImpl<mlir::Type> &inferredReturnTypes) {
  return detail::inferBooleanNullary(context, location, adaptor.getOperands(),
                                     inferredReturnTypes);
}

bool TerminalOp::isCompatibleReturnTypes(mlir::TypeRange lhs,
                                         mlir::TypeRange rhs) {
  return areCompatibleTypes(lhs, rhs);
}

mlir::LogicalResult NoEventOp::inferReturnTypes(
    mlir::MLIRContext *context, std::optional<mlir::Location> location,
    Adaptor adaptor, llvm::SmallVectorImpl<mlir::Type> &inferredReturnTypes) {
  return detail::inferSameAsOperand(context, location, adaptor.getOperands(),
                                    inferredReturnTypes);
}

bool NoEventOp::isCompatibleReturnTypes(mlir::TypeRange lhs,
                                        mlir::TypeRange rhs) {
  return areCompatibleTypes(lhs, rhs);
}

mlir::OpFoldResult NoEventOp::fold(FoldAdaptor adaptor) {
  return adaptor.getOperand();
}

mlir::LogicalResult SmoothOp::inferReturnTypes(
    mlir::MLIRContext *context, std::optional<mlir::Location> location,
    Adaptor adaptor, llvm::SmallVectorImpl<mlir::Type> &inferredReturnTypes) {
  mlir::ValueRange operands = adaptor.getOperands();

  if (mlir::failed(checkNumOperands(location, operands, 2))) {
    return mlir::failure();
  }

  inferredReturnTypes.push_back(operands[1].getType());
  return mlir::success();
}

bool SmoothOp::isCompatibleReturnTypes(mlir::TypeRange lhs,
                                       mlir::TypeRange rhs) {
  return areCompatibleTypes(lhs, rhs);
}

mlir::OpFoldResult SmoothOp::fold(FoldAdaptor adaptor) {
  return adaptor.getExpr();
}

mlir::LogicalResult SampleOp::inferReturnTypes(
    mlir::MLIRContext *context, std::optional<mlir::Location> location,
    Adaptor adaptor, llvm::SmallVectorImpl<mlir::Type> &inferredReturnTypes) {
  mlir::ValueRange operands = adaptor.getOperands();

  if (mlir::failed(checkNumOperands(location, operands, 2))) {
    return mlir::failure();
  }

  if (!isNumericType(operands[0].getType()) ||
      !isNumericType(operands[1].getType())) {
    return mlir::emitOptionalError(
        location, "start and interval must be numeric scalars");
  }

  inferredReturnTypes.push_back(BooleanType::get(context));
  return mlir::success();
}

bool SampleOp::isCompatibleReturnTypes(mlir::TypeRange lhs,
                                       mlir::TypeRange rhs) {
  return areCompatibleTypes(lhs, rhs);
}

mlir::LogicalResult PreOp::inferReturnTypes(
    mlir::MLIRContext *context, std::optional<mlir::Location> location,
    Adaptor adaptor, llvm::SmallVectorImpl<mlir::Type> &inferredReturnTypes) {
  return detail::inferSameAsOperand(context, location, adaptor.getOperands(),
                                    inferredReturnTypes);
}

bool PreOp::isCompatibleReturnTypes(mlir::TypeRange lhs, mlir::TypeRange rhs) {
  return areCompatibleTypes(lhs, rhs);
}

mlir::LogicalResult EdgeOp::inferReturnTypes(
    mlir::MLIRContext *context, std::optional<mlir::Location> location,
    Adaptor adaptor, llvm::SmallVectorImpl<mlir::Type> &inferredReturnTypes) {
  return detail::inferBooleanUnary(context, location, adaptor.getOperands(),
                                   inferredReturnTypes);
}

bool EdgeOp::isCompatibleReturnTypes(mlir::TypeRange lhs, mlir::TypeRange rhs) {
  return areCompatibleTypes(lhs, rhs);
}
} // namespace mlir::modelica

//===---------------------------------------------------------------------===//
// Binary min and max
//===---------------------------------------------------------------------===//

namespace mlir::modelica {
mlir::LogicalResult ChangeOp::inferReturnTypes(
    mlir::MLIRContext *context, std::optional<mlir::Location> location,
    Adaptor adaptor, llvm::SmallVectorImpl<mlir::Type> &inferredReturnTypes) {
  mlir::ValueRange operands = adaptor.getOperands();

  if (mlir::failed(checkNumOperands(location, operands, 1))) {
    return mlir::failure();
  }

  mlir::Type type = operands[0].getType();

  if (!isSimpleType(mlir::getElementTypeOrSelf(type))) {
    return mlir::emitOptionalError(
        location, "operand must be of simple type, but got ", type);
  }

  inferredReturnTypes.push_back(
      getValueType(getShape(type), BooleanType::get(context)));
  return mlir::success();
}

bool ChangeOp::isCompatibleReturnTypes(mlir::TypeRange lhs,
                                       mlir::TypeRange rhs) {
  return areCompatibleTypes(lhs, rhs);
}

mlir::LogicalResult MinOp::inferReturnTypes(
    mlir::MLIRContext *context, std::optional<mlir::Location> location,
    Adaptor adaptor, llvm::SmallVectorImpl<mlir::Type> &inferredReturnTypes) {
  return detail::inferMinMax(context, location, adaptor.getOperands(),
                             inferredReturnTypes);
}

bool MinOp::isCompatibleReturnTypes(mlir::TypeRange lhs, mlir::TypeRange rhs) {
  return areCompatibleTypes(lhs, rhs);
}

mlir::OpFoldResult MinOp::fold(FoldAdaptor adaptor) {
  return foldMinMax(getType(), adaptor.getLhs(), adaptor.getRhs(), true);
}

mlir::LogicalResult MaxOp::inferReturnTypes(
    mlir::MLIRContext *context, std::optional<mlir::Location> location,
    Adaptor adaptor, llvm::SmallVectorImpl<mlir::Type> &inferredReturnTypes) {
  return detail::inferMinMax(context, location, adaptor.getOperands(),
                             inferredReturnTypes);
}

bool MaxOp::isCompatibleReturnTypes(mlir::TypeRange lhs, mlir::TypeRange rhs) {
  return areCompatibleTypes(lhs, rhs);
}

mlir::OpFoldResult MaxOp::fold(FoldAdaptor adaptor) {
  return foldMinMax(getType(), adaptor.getLhs(), adaptor.getRhs(), false);
}
} // namespace mlir::modelica

//===---------------------------------------------------------------------===//
// MemberOp
//===---------------------------------------------------------------------===//

namespace mlir::modelica {
mlir::LogicalResult MemberOp::verify() {
  mlir::Type objectType = getObject().getType();

  if (!mlir::isa<ObjectType>(mlir::getElementTypeOrSelf(objectType))) {
    return emitOpError("operand must be an object or an array of objects, "
                       "but got ")
           << objectType;
  }

  // Slice operation: the dimensions of the array of
  // objects are prepended to the ones of the member.
  llvm::ArrayRef<int64_t> objectShape = modelica::getShape(objectType);
  llvm::ArrayRef<int64_t> resultShape = modelica::getShape(getType());

  if (resultShape.size() < objectShape.size()) {
    return emitOpError("result must have at least the dimensions of the "
                       "array of objects");
  }

  for (auto [objectDim, resultDim] : llvm::zip(objectShape, resultShape)) {
    if (!mlir::ShapedType::isDynamic(objectDim) &&
        !mlir::ShapedType::isDynamic(resultDim) && objectDim != resultDim) {
      return emitOpError("result dimensions don't match the dimensions of "
                         "the array of objects");
    }
  }

  return mlir::success();
}
} // namespace mlir::modelica

//===---------------------------------------------------------------------===//
// SubscriptOp
//===---------------------------------------------------------------------===//

namespace mlir::modelica {
void SubscriptOp::build(mlir::OpBuilder &builder, mlir::OperationState &state,
                        mlir::Type resultType, mlir::Value array,
                        mlir::ValueRange indices) {
  llvm::SmallVector<bool> colons(indices.size(), false);
  build(builder, state, resultType, array, indices,
        builder.getDenseBoolArrayAttr(colons));
}

mlir::ParseResult SubscriptOp::parse(mlir::OpAsmParser &parser,
                                     mlir::OperationState &result) {
  mlir::OpAsmParser::UnresolvedOperand array;
  llvm::SmallVector<mlir::OpAsmParser::UnresolvedOperand> indices;
  llvm::SmallVector<bool> colons;

  auto parseSubscript = [&]() -> mlir::ParseResult {
    if (mlir::succeeded(parser.parseOptionalColon())) {
      colons.push_back(true);
      return mlir::success();
    }

    colons.push_back(false);
    return parser.parseOperand(indices.emplace_back());
  };

  mlir::FunctionType functionType;
  llvm::SMLoc typesLoc;

  if (parser.parseOperand(array) ||
      parser.parseCommaSeparatedList(mlir::AsmParser::Delimiter::Square,
                                     parseSubscript) ||
      parser.parseOptionalAttrDict(result.attributes) ||
      parser.parseColon()) {
    return mlir::failure();
  }

  typesLoc = parser.getCurrentLocation();

  if (parser.parseType(functionType)) {
    return mlir::failure();
  }

  if (functionType.getNumInputs() != indices.size() + 1 ||
      functionType.getNumResults() != 1) {
    return parser.emitError(typesLoc, "expected the types of the array and of ")
           << indices.size() << " indices, and one result type";
  }

  result.addAttribute(getColonsAttrName(result.name),
                      parser.getBuilder().getDenseBoolArrayAttr(colons));

  llvm::SmallVector<mlir::OpAsmParser::UnresolvedOperand> operands;
  operands.push_back(array);
  llvm::append_range(operands, indices);

  if (parser.resolveOperands(operands, functionType.getInputs(), typesLoc,
                             result.operands)) {
    return mlir::failure();
  }

  result.addTypes(functionType.getResults());
  return mlir::success();
}

void SubscriptOp::print(mlir::OpAsmPrinter &printer) {
  printer << " " << getArray() << "[";

  auto indices = getIndices().begin();
  bool first = true;

  for (bool isColon : getColons()) {
    if (!first) {
      printer << ", ";
    }

    first = false;

    if (isColon) {
      printer << ":";
    } else {
      printer << *indices++;
    }
  }

  printer << "]";
  printer.printOptionalAttrDict((*this)->getAttrs(), {getColonsAttrName()});
  printer << " : ";
  printer.printFunctionalType(getOperation());
}

mlir::LogicalResult SubscriptOp::verify() {
  auto arrayType = mlir::cast<mlir::RankedTensorType>(getArray().getType());
  llvm::ArrayRef<bool> colons = getColons();

  size_t numIndices = llvm::count(colons, false);

  if (numIndices != getIndices().size()) {
    return emitOpError("expected ")
           << numIndices << " index operands, but got "
           << getIndices().size();
  }

  if (static_cast<int64_t>(colons.size()) > arrayType.getRank()) {
    return emitOpError("too many subscripts for an array of rank ")
           << arrayType.getRank();
  }

  // Compute the shape of the result.
  llvm::SmallVector<int64_t> shape;
  auto indices = getIndices().begin();

  for (auto [dim, isColon] : llvm::enumerate(colons)) {
    if (isColon) {
      shape.push_back(arrayType.getDimSize(dim));
      continue;
    }

    mlir::Type indexType = (*indices++).getType();
    mlir::Type indexElementType = mlir::getElementTypeOrSelf(indexType);

    if (!mlir::isa<IntegerType, BooleanType, EnumerationType>(
            indexElementType)) {
      return emitOpError("indices must be Integer, Boolean or enumeration "
                         "values, but got ")
             << indexType;
    }

    if (auto indexTensorType =
            mlir::dyn_cast<mlir::RankedTensorType>(indexType)) {
      if (indexTensorType.getRank() != 1) {
        return emitOpError("array indices must be vectors, but got ")
               << indexType;
      }

      shape.push_back(indexTensorType.getDimSize(0));
    }
  }

  // Trailing dimensions are selected entirely.
  for (int64_t dim = colons.size(); dim < arrayType.getRank(); ++dim) {
    shape.push_back(arrayType.getDimSize(dim));
  }

  mlir::Type expectedType = getValueType(shape, arrayType.getElementType());

  if (!areCompatibleTypes(expectedType, getType())) {
    return emitOpError("expected result type compatible with ")
           << expectedType << ", but got " << getType();
  }

  return mlir::success();
}
} // namespace mlir::modelica

//===---------------------------------------------------------------------===//
// CallOp
//===---------------------------------------------------------------------===//

namespace mlir::modelica {
size_t CallOp::getNumPositionalArgs() {
  size_t numNamedArgs = getArgNamesAttr() ? getArgNamesAttr().size() : 0;
  return getArgs().size() - numNamedArgs;
}

mlir::ParseResult CallOp::parse(mlir::OpAsmParser &parser,
                                mlir::OperationState &result) {
  mlir::SymbolRefAttr callee;
  llvm::SmallVector<mlir::OpAsmParser::UnresolvedOperand> args;
  llvm::SmallVector<mlir::Attribute> argNames;

  auto parseArgument = [&]() -> mlir::ParseResult {
    mlir::StringAttr name;

    if (mlir::succeeded(parser.parseOptionalSymbolName(name))) {
      if (parser.parseEqual()) {
        return mlir::failure();
      }

      argNames.push_back(name);
    } else if (!argNames.empty()) {
      return parser.emitError(parser.getCurrentLocation(),
                              "positional arguments must precede the named "
                              "ones");
    }

    return parser.parseOperand(args.emplace_back());
  };

  if (parser.parseAttribute(callee, getCalleeAttrName(result.name),
                            result.attributes) ||
      parser.parseCommaSeparatedList(mlir::AsmParser::Delimiter::Paren,
                                     parseArgument) ||
      parser.parseOptionalAttrDict(result.attributes) ||
      parser.parseColon()) {
    return mlir::failure();
  }

  llvm::SMLoc typesLoc = parser.getCurrentLocation();
  mlir::FunctionType functionType;

  if (parser.parseType(functionType) ||
      parser.resolveOperands(args, functionType.getInputs(), typesLoc,
                             result.operands)) {
    return mlir::failure();
  }

  if (!argNames.empty()) {
    result.addAttribute(getArgNamesAttrName(result.name),
                        parser.getBuilder().getArrayAttr(argNames));
  }

  result.addTypes(functionType.getResults());
  return mlir::success();
}

void CallOp::print(mlir::OpAsmPrinter &printer) {
  printer << " " << getCalleeAttr() << "(";

  size_t numPositionalArgs = getNumPositionalArgs();

  for (auto [index, arg] : llvm::enumerate(getArgs())) {
    if (index != 0) {
      printer << ", ";
    }

    if (index >= numPositionalArgs) {
      printer.printSymbolName(
          mlir::cast<mlir::StringAttr>(
              getArgNamesAttr()[index - numPositionalArgs])
              .getValue());

      printer << " = ";
    }

    printer << arg;
  }

  printer << ")";

  printer.printOptionalAttrDict((*this)->getAttrs(),
                                {getCalleeAttrName(), getArgNamesAttrName()});

  printer << " : ";
  printer.printFunctionalType(getArgs().getTypes(), getResultTypes());
}

mlir::LogicalResult CallOp::verify() {
  mlir::ArrayAttr argNames = getArgNamesAttr();

  if (!argNames) {
    return mlir::success();
  }

  if (argNames.size() > getArgs().size()) {
    return emitOpError("more argument names than arguments");
  }

  llvm::StringSet<> names;

  for (mlir::Attribute name : argNames) {
    if (!names.insert(mlir::cast<mlir::StringAttr>(name).getValue()).second) {
      return emitOpError("duplicate named argument ") << name;
    }
  }

  return mlir::success();
}
} // namespace mlir::modelica

//===---------------------------------------------------------------------===//
// Operators on connectors
//===---------------------------------------------------------------------===//

namespace {
/// Verify the operand of a stream operator.
mlir::LogicalResult verifyStreamOperand(mlir::Operation *op,
                                        mlir::Value operand) {
  if (mlir::failed(
          verifyComponentReference(op, operand, "stream variable"))) {
    return mlir::failure();
  }

  if (!mlir::isa<RealType>(mlir::getElementTypeOrSelf(operand.getType()))) {
    return op->emitOpError("stream variable must be Real, but got ")
           << operand.getType();
  }

  return mlir::success();
}
} // namespace

namespace mlir::modelica {
mlir::LogicalResult InStreamOp::inferReturnTypes(
    mlir::MLIRContext *context, std::optional<mlir::Location> location,
    Adaptor adaptor, llvm::SmallVectorImpl<mlir::Type> &inferredReturnTypes) {
  return detail::inferSameAsOperand(context, location, adaptor.getOperands(),
                                    inferredReturnTypes);
}

bool InStreamOp::isCompatibleReturnTypes(mlir::TypeRange lhs,
                                         mlir::TypeRange rhs) {
  return areCompatibleTypes(lhs, rhs);
}

mlir::LogicalResult InStreamOp::verify() {
  return verifyStreamOperand(getOperation(), getOperand());
}

mlir::LogicalResult ActualStreamOp::inferReturnTypes(
    mlir::MLIRContext *context, std::optional<mlir::Location> location,
    Adaptor adaptor, llvm::SmallVectorImpl<mlir::Type> &inferredReturnTypes) {
  return detail::inferSameAsOperand(context, location, adaptor.getOperands(),
                                    inferredReturnTypes);
}

bool ActualStreamOp::isCompatibleReturnTypes(mlir::TypeRange lhs,
                                             mlir::TypeRange rhs) {
  return areCompatibleTypes(lhs, rhs);
}

mlir::LogicalResult ActualStreamOp::verify() {
  return verifyStreamOperand(getOperation(), getOperand());
}

mlir::LogicalResult CardinalityOp::inferReturnTypes(
    mlir::MLIRContext *context, std::optional<mlir::Location> location,
    Adaptor adaptor, llvm::SmallVectorImpl<mlir::Type> &inferredReturnTypes) {
  mlir::ValueRange operands = adaptor.getOperands();

  if (mlir::failed(checkNumOperands(location, operands, 1))) {
    return mlir::failure();
  }

  inferredReturnTypes.push_back(IntegerType::get(context));
  return mlir::success();
}

bool CardinalityOp::isCompatibleReturnTypes(mlir::TypeRange lhs,
                                            mlir::TypeRange rhs) {
  return areCompatibleTypes(lhs, rhs);
}

mlir::LogicalResult CardinalityOp::verify() {
  return verifyComponentReference(getOperation(), getOperand(), "connector");
}

mlir::LogicalResult SpatialDistributionOp::verify() {
  for (mlir::Value value : {getIn0(), getIn1(), getX()}) {
    if (!isNumericType(value.getType())) {
      return emitOpError("in0, in1 and x must be numeric scalars");
    }
  }

  for (mlir::Value value : {getInitialPoints(), getInitialValues()}) {
    if (!value) {
      continue;
    }

    auto tensorType = mlir::dyn_cast<mlir::RankedTensorType>(value.getType());

    if (!tensorType || tensorType.getRank() != 1 ||
        !isNumericType(tensorType.getElementType())) {
      return emitOpError("initial points and values must be numeric "
                         "vectors");
    }
  }

  return mlir::success();
}

mlir::LogicalResult GetInstanceNameOp::inferReturnTypes(
    mlir::MLIRContext *context, std::optional<mlir::Location> location,
    Adaptor adaptor, llvm::SmallVectorImpl<mlir::Type> &inferredReturnTypes) {
  mlir::ValueRange operands = adaptor.getOperands();

  if (mlir::failed(checkNumOperands(location, operands, 0))) {
    return mlir::failure();
  }

  inferredReturnTypes.push_back(StringType::get(context));
  return mlir::success();
}

bool GetInstanceNameOp::isCompatibleReturnTypes(mlir::TypeRange lhs,
                                                mlir::TypeRange rhs) {
  return areCompatibleTypes(lhs, rhs);
}

mlir::LogicalResult ConnectionsIsRootOp::inferReturnTypes(
    mlir::MLIRContext *context, std::optional<mlir::Location> location,
    Adaptor adaptor, llvm::SmallVectorImpl<mlir::Type> &inferredReturnTypes) {
  return detail::inferConnectionsPredicate(
      context, location, adaptor.getOperands(), inferredReturnTypes);
}

bool ConnectionsIsRootOp::isCompatibleReturnTypes(mlir::TypeRange lhs,
                                                  mlir::TypeRange rhs) {
  return areCompatibleTypes(lhs, rhs);
}

mlir::LogicalResult ConnectionsIsRootOp::verify() {
  return verifyComponentReference(getOperation(), getOperand(), "node");
}

mlir::LogicalResult ConnectionsRootedOp::inferReturnTypes(
    mlir::MLIRContext *context, std::optional<mlir::Location> location,
    Adaptor adaptor, llvm::SmallVectorImpl<mlir::Type> &inferredReturnTypes) {
  return detail::inferConnectionsPredicate(
      context, location, adaptor.getOperands(), inferredReturnTypes);
}

bool ConnectionsRootedOp::isCompatibleReturnTypes(mlir::TypeRange lhs,
                                                  mlir::TypeRange rhs) {
  return areCompatibleTypes(lhs, rhs);
}

mlir::LogicalResult ConnectionsRootedOp::verify() {
  return verifyComponentReference(getOperation(), getOperand(), "node");
}

mlir::LogicalResult ConnectionsUniqueRootIndicesOp::inferReturnTypes(
    mlir::MLIRContext *context, std::optional<mlir::Location> location,
    Adaptor adaptor, llvm::SmallVectorImpl<mlir::Type> &inferredReturnTypes) {
  mlir::ValueRange operands = adaptor.getOperands();

  if (mlir::failed(checkNumOperands(location, operands, 3))) {
    return mlir::failure();
  }

  mlir::Type roots = operands[0].getType();
  mlir::Type nodes = operands[1].getType();

  if (getRank(roots) != 1 || getRank(nodes) != 1) {
    return mlir::emitOptionalError(location,
                                   "roots and nodes must be vectors, but got ",
                                   roots, " and ", nodes);
  }

  inferredReturnTypes.push_back(mlir::RankedTensorType::get(
      {getShape(roots)[0]}, IntegerType::get(context)));

  return mlir::success();
}

bool ConnectionsUniqueRootIndicesOp::isCompatibleReturnTypes(
    mlir::TypeRange lhs, mlir::TypeRange rhs) {
  return areCompatibleTypes(lhs, rhs);
}

mlir::LogicalResult ConnectionsUniqueRootIndicesOp::verify() {
  if (mlir::failed(
          verifyComponentReference(getOperation(), getRoots(), "roots"))) {
    return mlir::failure();
  }

  return verifyComponentReference(getOperation(), getNodes(), "nodes");
}
} // namespace mlir::modelica

//===---------------------------------------------------------------------===//
// Utilities
//===---------------------------------------------------------------------===//

namespace {
/// Optional keyword corresponding to a unit attribute.
struct Flag {
  llvm::StringLiteral keyword;
  llvm::StringLiteral attrName;
};

/// Prefixes of element declarations, in the order of the grammar.
constexpr Flag kElementPrefixes[] = {
    {"redeclare", "redeclare"}, {"each", "each"},
    {"final", "final"},         {"inner", "inner"},
    {"outer", "outer"},         {"replaceable", "replaceable"}};

void parseFlags(mlir::OpAsmParser &parser, mlir::OperationState &result,
                llvm::ArrayRef<Flag> flags) {
  for (const Flag &flag : flags) {
    if (mlir::succeeded(parser.parseOptionalKeyword(flag.keyword))) {
      result.addAttribute(flag.attrName, parser.getBuilder().getUnitAttr());
    }
  }
}

void printFlags(mlir::OpAsmPrinter &printer, mlir::Operation *op,
                llvm::ArrayRef<Flag> flags,
                llvm::SmallVectorImpl<llvm::StringRef> &elidedAttrs) {
  for (const Flag &flag : flags) {
    elidedAttrs.push_back(flag.attrName);

    if (op->getAttr(flag.attrName)) {
      printer << " " << flag.keyword;
    }
  }
}

/// Parse the optional 'protected' keyword of an element, storing its
/// access.
void parseAccess(mlir::OpAsmParser &parser, mlir::OperationState &result,
                 llvm::StringRef attrName) {
  if (mlir::succeeded(
          parser.parseOptionalKeyword(stringifyAccess(Access::Protected)))) {
    result.addAttribute(
        attrName, AccessAttr::get(parser.getContext(), Access::Protected));
  }
}

/// Print the 'protected' keyword of a protected element.
void printAccess(mlir::OpAsmPrinter &printer, Access access) {
  if (access == Access::Protected) {
    printer << " " << stringifyAccess(access);
  }
}

/// Parse an optional keyword among the cases of an enumeration, storing the
/// corresponding attribute.
template <typename EnumAttr, typename Enum>
void parseOptionalEnumKeyword(mlir::OpAsmParser &parser,
                              mlir::OperationState &result,
                              llvm::StringRef attrName,
                              llvm::ArrayRef<Enum> cases,
                              llvm::StringRef (*stringify)(Enum)) {
  for (Enum value : cases) {
    if (mlir::succeeded(parser.parseOptionalKeyword(stringify(value)))) {
      result.addAttribute(attrName,
                          EnumAttr::get(parser.getContext(), value));
      return;
    }
  }
}

mlir::ParseResult parseDimensions(mlir::OpAsmParser &parser,
                                  mlir::OperationState &result) {
  llvm::SmallVector<mlir::Attribute> dimensions;

  auto parseDimension = [&]() -> mlir::ParseResult {
    mlir::Attribute dimension = DimensionAttr::parse(parser, nullptr);

    if (!dimension) {
      return mlir::failure();
    }

    dimensions.push_back(dimension);
    return mlir::success();
  };

  if (parser.parseCommaSeparatedList(mlir::AsmParser::Delimiter::Square,
                                     parseDimension)) {
    return mlir::failure();
  }

  result.addAttribute("dimensions",
                      parser.getBuilder().getArrayAttr(dimensions));

  return mlir::success();
}

void printDimensions(mlir::OpAsmPrinter &printer, mlir::ArrayAttr dimensions) {
  printer << "[";

  llvm::interleaveComma(dimensions, printer, [&](mlir::Attribute attr) {
    auto dimension = mlir::cast<DimensionAttr>(attr);

    switch (dimension.getKind()) {
    case DimensionKind::colon:
      printer << ":";
      break;

    case DimensionKind::fixed:
      printer << dimension.getSize();
      break;

    case DimensionKind::expression:
      printer << "?";
      break;

    case DimensionKind::boolean:
      printer << "Boolean";
      break;

    case DimensionKind::enumeration:
      printer.printAttribute(dimension.getEnumeration());
      break;
    }
  });

  printer << "]";
}

/// Verify the dimensions of a declaration against the values yielded by the
/// region computing them.
mlir::LogicalResult verifyDimensions(mlir::Operation *op,
                                     mlir::ArrayAttr dimensions,
                                     mlir::Region &region) {
  size_t numExpressions = llvm::count_if(dimensions, [](mlir::Attribute attr) {
    return mlir::cast<DimensionAttr>(attr).getKind() ==
           DimensionKind::expression;
  });

  if (numExpressions == 0) {
    if (!region.empty()) {
      return op->emitOpError("dimensions region must be empty if no "
                             "dimension is given by an expression");
    }

    return mlir::success();
  }

  auto values = getYieldedValues(op, region, "dimensions", numExpressions,
                                 numExpressions);

  if (mlir::failed(values)) {
    return mlir::failure();
  }

  for (mlir::Value value : *values) {
    if (!mlir::isa<IntegerType>(value.getType())) {
      return op->emitOpError("dimensions must be Integer scalars, but got ")
             << value.getType();
    }
  }

  return mlir::success();
}

/// Get whether the region is one where elements can be modified or
/// redeclared.
bool isModificationRegion(mlir::Region *region) {
  mlir::Operation *parentOp = region->getParentOp();

  if (auto componentOp = mlir::dyn_cast<ComponentOp>(parentOp)) {
    return region == &componentOp.getModificationRegion() ||
           region == &componentOp.getConstraintRegion();
  }

  if (auto extendsOp = mlir::dyn_cast<ExtendsOp>(parentOp)) {
    return region == &extendsOp.getModificationRegion();
  }

  if (auto variableOp = mlir::dyn_cast<VariableOp>(parentOp)) {
    return region == &variableOp.getModificationRegion();
  }

  return mlir::isa<ModifyOp, ConstrainedByOp>(parentOp);
}

/// Verify the context in which a class, enumeration or component is declared.
mlir::LogicalResult verifyElementContext(mlir::Operation *op) {
  mlir::Operation *parentOp = op->getParentOp();

  auto hasFlag = [&](llvm::StringRef name) {
    return static_cast<bool>(op->getAttr(name));
  };

  auto access = op->getAttrOfType<AccessAttr>("access");
  bool isProtected = access && access.getValue() == Access::Protected;

  if (mlir::isa<mlir::ModuleOp>(parentOp)) {
    // Top-level definitions can only be final.
    if (mlir::isa<ComponentOp>(op)) {
      return op->emitOpError("components must be declared within classes");
    }

    if (isProtected) {
      return op->emitOpError("top-level definitions can't be protected");
    }

    for (const Flag &flag : kElementPrefixes) {
      if (flag.keyword != "final" && hasFlag(flag.attrName)) {
        return op->emitOpError("top-level definitions can't be ")
               << flag.keyword;
      }
    }

    return mlir::success();
  }

  if (mlir::isa<ClassInterface>(parentOp)) {
    if (hasFlag("each")) {
      return op->emitOpError("'each' is allowed only within modifications");
    }

    return mlir::success();
  }

  if (!isModificationRegion(op->getParentRegion())) {
    return op->emitOpError("elements can be declared only within the "
                           "modification regions of the parent operation");
  }

  if (!hasFlag("redeclare") && !hasFlag("replaceable")) {
    return op->emitOpError("elements declared within modifications must be "
                           "redeclare or replaceable");
  }

  if (isProtected || hasFlag("inner") || hasFlag("outer")) {
    return op->emitOpError("elements declared within modifications can't be "
                           "protected, inner or outer");
  }

  return mlir::success();
}
} // namespace

//===---------------------------------------------------------------------===//
// Classes
//===---------------------------------------------------------------------===//

namespace {
/// Elements found within the body of a class.
struct ClassContent {
  size_t numExtends = 0;
  size_t numInheritedExtends = 0;
  size_t numConstrainedBy = 0;
  size_t numExternal = 0;
  size_t numImports = 0;
  size_t numInstanceElements = 0;
  llvm::SmallVector<mlir::Operation *> classes;
  llvm::SmallVector<ComponentOp> components;
  llvm::SmallVector<mlir::Operation *> sections;

  /// Get the number of elements other than extends-clauses and constraining
  /// clauses.
  size_t getNumOtherElements() const {
    return numExternal + numImports + numInstanceElements + classes.size() +
           components.size() + sections.size();
  }
};

/// Verify the properties shared by the operations representing the
/// definition of a class, and collect the content of its body.
mlir::LogicalResult verifyClass(ClassInterface classOp, bool isDerivative,
                                ClassContent &content) {
  mlir::Operation *op = classOp.getOperation();

  if (mlir::failed(verifyElementContext(op))) {
    return mlir::failure();
  }

  int numDefinitionForms = static_cast<int>(classOp.getShortDefinition()) +
                           static_cast<int>(classOp.getClassExtends()) +
                           static_cast<int>(isDerivative);

  if (numDefinitionForms > 1) {
    return op->emitOpError("a class can't be at the same time a short class "
                           "definition, a class-extends redeclaration or a "
                           "derivative definition");
  }

  if (classOp.getClassExtends() && !op->getAttr("redeclare")) {
    return op->emitOpError("class-extends redeclarations must be explicitly "
                           "redeclare");
  }

  for (mlir::Operation &nested : *classOp.getBody()) {
    if (auto extendsOp = mlir::dyn_cast<ExtendsOp>(nested)) {
      if (extendsOp.getBaseClass()) {
        ++content.numExtends;
      } else {
        ++content.numInheritedExtends;
      }
    } else if (mlir::isa<ConstrainedByOp>(nested)) {
      ++content.numConstrainedBy;
    } else if (mlir::isa<ExternalOp>(nested)) {
      ++content.numExternal;
    } else if (mlir::isa<ImportOp>(nested)) {
      ++content.numImports;
    } else if (mlir::isa<ClassInterface, EnumerationOp>(nested)) {
      content.classes.push_back(&nested);
    } else if (auto componentOp = mlir::dyn_cast<ComponentOp>(nested)) {
      content.components.push_back(componentOp);
    } else if (mlir::isa<EquationSectionOp, AlgorithmSectionOp>(nested)) {
      content.sections.push_back(&nested);
    } else if (mlir::isa<VariableOp, InstanceOp>(nested)) {
      ++content.numInstanceElements;
    } else {
      return nested.emitOpError("is not allowed within the body of a class");
    }
  }

  if (content.numConstrainedBy > 1) {
    return op->emitOpError("can't have more than one constraining clause");
  }

  if (content.numConstrainedBy != 0 && !classOp.getReplaceable()) {
    return op->emitOpError("only replaceable classes can have a constraining "
                           "clause");
  }

  if (content.numExternal != 0 && !mlir::isa<FunctionOp>(op)) {
    return op->emitOpError("only functions can have an external clause");
  }

  if (content.numExternal > 1) {
    return op->emitOpError("can't have more than one external clause");
  }

  if (classOp.getShortDefinition() &&
      (content.numExtends != 1 || content.numInheritedExtends != 0 ||
       content.getNumOtherElements() != 0)) {
    return op->emitOpError("short class definitions must contain exactly one "
                           "extends-clause");
  }

  // Extends-clauses without base class in other classes are reported by the
  // verifier of the extends-clause.
  if (classOp.getClassExtends() && content.numInheritedExtends != 1) {
    return op->emitOpError("class-extends redeclarations must contain exactly "
                           "one extends-clause without base class");
  }

  // Classes resulting from the instantiation.
  if (content.numInstanceElements != 0) {
    if (!mlir::isa<mlir::ModuleOp>(op->getParentOp())) {
      return op->emitOpError("instantiated classes must be top-level "
                             "definitions");
    }

    if (content.numExtends != 0 || content.numInheritedExtends != 0 ||
        content.numConstrainedBy != 0 || content.numImports != 0 ||
        !content.classes.empty() || !content.components.empty()) {
      return op->emitOpError("instantiated classes can contain only "
                             "variables, instances, and equation and "
                             "algorithm sections");
    }
  }

  return mlir::success();
}

/// Verify that a class has no equation and algorithm sections.
mlir::LogicalResult verifyNoSections(const ClassContent &content,
                                     llvm::StringRef restriction) {
  if (!content.sections.empty()) {
    return content.sections.front()->emitOpError()
           << "is not allowed within " << restriction;
  }

  return mlir::success();
}

/// Verify that a class has no components.
mlir::LogicalResult verifyNoComponents(const ClassContent &content,
                                       llvm::StringRef restriction) {
  if (!content.components.empty()) {
    return content.components.front()->emitOpError()
           << "is not allowed within " << restriction;
  }

  return mlir::success();
}
} // namespace

namespace mlir::modelica {
mlir::LogicalResult ClassOp::verify() {
  ClassContent content;
  return verifyClass(*this, false, content);
}

mlir::LogicalResult ModelOp::verify() {
  ClassContent content;
  return verifyClass(*this, false, content);
}

mlir::LogicalResult BlockOp::verify() {
  ClassContent content;
  return verifyClass(*this, false, content);
}

mlir::LogicalResult RecordOp::verify() {
  ClassContent content;

  if (mlir::failed(verifyClass(*this, false, content))) {
    return mlir::failure();
  }

  return verifyNoSections(content, "records");
}

mlir::LogicalResult ConnectorOp::verify() {
  ClassContent content;

  if (mlir::failed(verifyClass(*this, false, content))) {
    return mlir::failure();
  }

  return verifyNoSections(content, "connectors");
}

mlir::LogicalResult TypeOp::verify() {
  ClassContent content;

  if (mlir::failed(verifyClass(*this, false, content)) ||
      mlir::failed(verifyNoComponents(content, "types")) ||
      mlir::failed(verifyNoSections(content, "types"))) {
    return mlir::failure();
  }

  return mlir::success();
}

mlir::LogicalResult PackageOp::verify() {
  ClassContent content;

  if (mlir::failed(verifyClass(*this, false, content)) ||
      mlir::failed(verifyNoSections(content, "packages"))) {
    return mlir::failure();
  }

  for (ComponentOp componentOp : content.components) {
    if (componentOp.getVariability() != Variability::constant) {
      return componentOp.emitOpError("packages can contain only constant "
                                     "components");
    }
  }

  return mlir::success();
}

mlir::LogicalResult FunctionOp::verify() {
  if (static_cast<bool>(getDerivativeOfAttr()) !=
      static_cast<bool>(getDerivativeArgsAttr())) {
    return emitOpError("the function and its arguments must be specified "
                       "together for derivative definitions");
  }

  ClassContent content;

  if (mlir::failed(
          verifyClass(*this, getDerivativeOfAttr() != nullptr, content))) {
    return mlir::failure();
  }

  for (mlir::Operation *sectionOp : content.sections) {
    if (mlir::isa<EquationSectionOp>(sectionOp)) {
      return sectionOp->emitOpError("is not allowed within functions");
    }

    if (mlir::cast<AlgorithmSectionOp>(sectionOp).getInitial()) {
      return sectionOp->emitOpError("functions can't have initial "
                                    "algorithms");
    }
  }

  if (getDerivativeOfAttr() &&
      (content.numExtends != 0 || content.getNumOtherElements() != 0)) {
    return emitOpError("derivative definitions must have an empty body");
  }

  return mlir::success();
}

mlir::LogicalResult OperatorOp::verify() {
  ClassContent content;

  if (mlir::failed(verifyClass(*this, false, content)) ||
      mlir::failed(verifyNoComponents(content, "operators")) ||
      mlir::failed(verifyNoSections(content, "operators"))) {
    return mlir::failure();
  }

  for (mlir::Operation *nested : content.classes) {
    if (!mlir::isa<FunctionOp>(nested)) {
      return nested->emitOpError("is not allowed within operators");
    }
  }

  return mlir::success();
}
} // namespace mlir::modelica

//===---------------------------------------------------------------------===//
// EnumerationOp
//===---------------------------------------------------------------------===//

namespace mlir::modelica {
mlir::ParseResult EnumerationOp::parse(mlir::OpAsmParser &parser,
                                       mlir::OperationState &result) {
  parseAccess(parser, result, getAccessAttrName(result.name));
  parseFlags(parser, result, kElementPrefixes);

  if (mlir::succeeded(parser.parseOptionalKeyword("unspecified"))) {
    result.addAttribute(getUnspecifiedAttrName(result.name),
                        parser.getBuilder().getUnitAttr());
  }

  mlir::StringAttr name;

  if (parser.parseSymbolName(name, getSymNameAttrName(result.name),
                             result.attributes) ||
      parser.parseOptionalAttrDictWithKeyword(result.attributes)) {
    return mlir::failure();
  }

  return parseRegionWithBlock(parser, *result.addRegion());
}

void EnumerationOp::print(mlir::OpAsmPrinter &printer) {
  llvm::SmallVector<llvm::StringRef> elidedAttrs = {getSymNameAttrName(),
                                                    getUnspecifiedAttrName()};

  elidedAttrs.push_back(getAccessAttrName());
  printAccess(printer, getAccess());
  printFlags(printer, getOperation(), kElementPrefixes, elidedAttrs);

  if (getUnspecified()) {
    printer << " unspecified";
  }

  printer << " ";
  printer.printSymbolName(getSymName());
  printAttributes(printer, getOperation(), elidedAttrs);
  printer << " ";
  printer.printRegion(getBodyRegion(), false);
}

mlir::LogicalResult EnumerationOp::verify() {
  if (mlir::failed(verifyElementContext(getOperation()))) {
    return mlir::failure();
  }

  size_t numLiterals = 0;
  size_t numConstrainedBy = 0;

  for (mlir::Operation &op : *getBody()) {
    if (mlir::isa<EnumLiteralOp>(op)) {
      ++numLiterals;
    } else if (mlir::isa<ConstrainedByOp>(op)) {
      ++numConstrainedBy;
    } else {
      return op.emitOpError("is not allowed within an enumeration");
    }
  }

  if (getUnspecified() && numLiterals != 0) {
    return emitOpError("unspecified enumerations can't have literals");
  }

  if (numConstrainedBy > 1) {
    return emitOpError("can't have more than one constraining clause");
  }

  if (numConstrainedBy != 0 && !getReplaceable()) {
    return emitOpError("only replaceable enumerations can have a "
                       "constraining clause");
  }

  return mlir::success();
}
} // namespace mlir::modelica

//===---------------------------------------------------------------------===//
// ConstrainedByOp
//===---------------------------------------------------------------------===//

namespace mlir::modelica {
mlir::LogicalResult ConstrainedByOp::verifyRegions() {
  return verifyModificationRegion(getOperation(), getModificationRegion());
}
} // namespace mlir::modelica

//===---------------------------------------------------------------------===//
// ComponentOp
//===---------------------------------------------------------------------===//

namespace mlir::modelica {
void ComponentOp::build(mlir::OpBuilder &builder, mlir::OperationState &state,
                        llvm::StringRef name, mlir::SymbolRefAttr className,
                        mlir::Type type) {
  state.addAttribute(getSymNameAttrName(state.name),
                     builder.getStringAttr(name));

  state.addAttribute(getClassNameAttrName(state.name), className);
  state.addAttribute(getTypeAttrName(state.name), mlir::TypeAttr::get(type));

  for (int i = 0; i < 4; ++i) {
    state.addRegion();
  }
}

mlir::ParseResult ComponentOp::parse(mlir::OpAsmParser &parser,
                                     mlir::OperationState &result) {
  parseAccess(parser, result, getAccessAttrName(result.name));
  parseFlags(parser, result, kElementPrefixes);

  parseOptionalEnumKeyword<ConnectorKindAttr>(
      parser, result, getConnectorKindAttrName(result.name),
      {ConnectorKind::flow, ConnectorKind::stream}, stringifyConnectorKind);

  parseOptionalEnumKeyword<VariabilityAttr>(
      parser, result, getVariabilityAttrName(result.name),
      {Variability::discrete, Variability::parameter, Variability::constant},
      stringifyVariability);

  parseOptionalEnumKeyword<CausalityAttr>(
      parser, result, getCausalityAttrName(result.name),
      {Causality::input, Causality::output}, stringifyCausality);

  mlir::StringAttr name;
  mlir::SymbolRefAttr className;
  mlir::Type type;

  if (parser.parseSymbolName(name, getSymNameAttrName(result.name),
                             result.attributes) ||
      parser.parseColon() ||
      parser.parseAttribute(className, getClassNameAttrName(result.name),
                            result.attributes) ||
      parser.parseArrow() || parser.parseType(type)) {
    return mlir::failure();
  }

  result.addAttribute(getTypeAttrName(result.name), mlir::TypeAttr::get(type));

  mlir::Region *dimensionsRegion = result.addRegion();
  mlir::Region *modificationRegion = result.addRegion();
  mlir::Region *conditionRegion = result.addRegion();
  mlir::Region *constraintRegion = result.addRegion();

  if (parseOptionalRegion(parser, *modificationRegion)) {
    return mlir::failure();
  }

  if (mlir::succeeded(parser.parseOptionalKeyword("dims"))) {
    if (parseDimensions(parser, result) ||
        parseOptionalRegion(parser, *dimensionsRegion)) {
      return mlir::failure();
    }
  }

  if (mlir::succeeded(parser.parseOptionalKeyword("if"))) {
    if (parser.parseRegion(*conditionRegion)) {
      return mlir::failure();
    }
  }

  if (mlir::succeeded(parser.parseOptionalKeyword("constrainedby"))) {
    mlir::SymbolRefAttr constrainingClass;

    if (parser.parseAttribute(constrainingClass,
                              getConstrainingClassAttrName(result.name),
                              result.attributes) ||
        parseOptionalRegion(parser, *constraintRegion)) {
      return mlir::failure();
    }
  }

  return parser.parseOptionalAttrDictWithKeyword(result.attributes);
}

void ComponentOp::print(mlir::OpAsmPrinter &printer) {
  llvm::SmallVector<llvm::StringRef> elidedAttrs = {
      getSymNameAttrName(),      getClassNameAttrName(),
      getTypeAttrName(),         getConnectorKindAttrName(),
      getVariabilityAttrName(),  getCausalityAttrName(),
      getDimensionsAttrName(),   getConstrainingClassAttrName()};

  elidedAttrs.push_back(getAccessAttrName());
  printAccess(printer, getAccess());
  printFlags(printer, getOperation(), kElementPrefixes, elidedAttrs);

  if (auto connectorKind = getConnectorKind()) {
    printer << " " << stringifyConnectorKind(*connectorKind);
  }

  if (auto variability = getVariability()) {
    printer << " " << stringifyVariability(*variability);
  }

  if (auto causality = getCausality()) {
    printer << " " << stringifyCausality(*causality);
  }

  printer << " ";
  printer.printSymbolName(getSymName());
  printer << " : " << getClassNameAttr() << " -> " << getType();

  printOptionalRegion(printer, getModificationRegion());

  if (!getDimensions().empty()) {
    printer << " dims ";
    printDimensions(printer, getDimensions());
    printOptionalRegion(printer, getDimensionsRegion());
  }

  printOptionalRegion(printer, getConditionRegion(), "if");

  if (auto constrainingClass = getConstrainingClassAttr()) {
    printer << " constrainedby " << constrainingClass;
    printOptionalRegion(printer, getConstraintRegion());
  }

  printAttributes(printer, getOperation(), elidedAttrs);
}

mlir::LogicalResult ComponentOp::verify() {
  if (mlir::failed(verifyElementContext(getOperation()))) {
    return mlir::failure();
  }

  mlir::Type type = getType();

  if (!isScalarType(type)) {
    auto tensorType = mlir::dyn_cast<mlir::RankedTensorType>(type);

    if (!tensorType || !isScalarType(tensorType.getElementType())) {
      return emitOpError("invalid component type ") << type;
    }
  }

  if (static_cast<int64_t>(getDimensions().size()) >
      static_cast<int64_t>(modelica::getShape(type).size())) {
    return emitOpError("the type ")
           << type << " has less dimensions than the declared ones";
  }

  if (mlir::failed(verifyDimensions(getOperation(), getDimensions(),
                                    getDimensionsRegion()))) {
    return mlir::failure();
  }

  if (mlir::failed(verifyModificationRegion(getOperation(),
                                            getModificationRegion())) ||
      mlir::failed(verifyModificationRegion(getOperation(),
                                            getConstraintRegion()))) {
    return mlir::failure();
  }

  if (!getConditionRegion().empty() &&
      mlir::failed(verifyCondition(getOperation(), getConditionRegion()))) {
    return mlir::failure();
  }

  if (!getConstraintRegion().empty() && !getConstrainingClassAttr()) {
    return emitOpError("the constraining modification requires a "
                       "constraining class");
  }

  if (getConstrainingClassAttr() && !getReplaceable()) {
    return emitOpError("only replaceable components can have a constraining "
                       "clause");
  }

  return mlir::success();
}
} // namespace mlir::modelica

//===---------------------------------------------------------------------===//
// ExtendsOp
//===---------------------------------------------------------------------===//

namespace mlir::modelica {
mlir::ParseResult ExtendsOp::parse(mlir::OpAsmParser &parser,
                                   mlir::OperationState &result) {
  parseAccess(parser, result, getAccessAttrName(result.name));

  if (mlir::failed(parser.parseOptionalKeyword("inherited"))) {
    mlir::SymbolRefAttr baseClass;

    if (parser.parseAttribute(baseClass, getBaseClassAttrName(result.name),
                              result.attributes)) {
      return mlir::failure();
    }
  }

  parseOptionalEnumKeyword<CausalityAttr>(
      parser, result, getCausalityAttrName(result.name),
      {Causality::input, Causality::output}, stringifyCausality);

  mlir::Region *dimensionsRegion = result.addRegion();
  mlir::Region *modificationRegion = result.addRegion();

  if (parseOptionalRegion(parser, *modificationRegion)) {
    return mlir::failure();
  }

  if (mlir::succeeded(parser.parseOptionalKeyword("dims"))) {
    if (parseDimensions(parser, result) ||
        parseOptionalRegion(parser, *dimensionsRegion)) {
      return mlir::failure();
    }
  }

  return parser.parseOptionalAttrDictWithKeyword(result.attributes);
}

void ExtendsOp::print(mlir::OpAsmPrinter &printer) {
  llvm::SmallVector<llvm::StringRef> elidedAttrs = {
      getAccessAttrName(), getBaseClassAttrName(), getCausalityAttrName(),
      getDimensionsAttrName()};

  printAccess(printer, getAccess());

  if (auto baseClass = getBaseClassAttr()) {
    printer << " " << baseClass;
  } else {
    printer << " inherited";
  }

  if (auto causality = getCausality()) {
    printer << " " << stringifyCausality(*causality);
  }

  printOptionalRegion(printer, getModificationRegion());

  if (!getDimensions().empty()) {
    printer << " dims ";
    printDimensions(printer, getDimensions());
    printOptionalRegion(printer, getDimensionsRegion());
  }

  printAttributes(printer, getOperation(), elidedAttrs);
}

mlir::LogicalResult ExtendsOp::verify() {
  auto classOp = mlir::cast<ClassInterface>(getOperation()->getParentOp());

  if (!getBaseClassAttr() && !classOp.getClassExtends()) {
    return emitOpError("the base class can be omitted only within "
                       "class-extends redeclarations");
  }

  if ((getCausality() || !getDimensions().empty()) &&
      !classOp.getShortDefinition()) {
    return emitOpError("input / output prefixes and array dimensions are "
                       "allowed only within short class definitions");
  }

  if (classOp.getShortDefinition() && getAccess() == Access::Protected) {
    return emitOpError("the extends-clause of a short class definition "
                       "can't be protected");
  }

  if (classOp.getShortDefinition() && !getModificationRegion().empty()) {
    // Selective model extension is not available for short class definitions.
    for (mlir::Operation &op : getModificationRegion().front()) {
      if (mlir::isa<DeselectOp, DeselectConnectOp>(op)) {
        return op.emitOpError("is not allowed within short class definitions");
      }
    }
  }

  if (mlir::failed(verifyDimensions(getOperation(), getDimensions(),
                                    getDimensionsRegion()))) {
    return mlir::failure();
  }

  return verifyModificationRegion(getOperation(), getModificationRegion());
}
} // namespace mlir::modelica

//===---------------------------------------------------------------------===//
// ImportOp
//===---------------------------------------------------------------------===//

namespace mlir::modelica {
mlir::ParseResult ImportOp::parse(mlir::OpAsmParser &parser,
                                  mlir::OperationState &result) {
  parseAccess(parser, result, getAccessAttrName(result.name));

  mlir::SymbolRefAttr first;
  llvm::SMLoc firstLoc = parser.getCurrentLocation();

  if (parser.parseAttribute(first)) {
    return mlir::failure();
  }

  if (mlir::succeeded(parser.parseOptionalEqual())) {
    auto alias = mlir::dyn_cast<mlir::FlatSymbolRefAttr>(first);

    if (!alias) {
      return parser.emitError(firstLoc, "the alias must be a simple name");
    }

    mlir::SymbolRefAttr path;

    if (parser.parseAttribute(path)) {
      return mlir::failure();
    }

    result.addAttribute(getAliasAttrName(result.name), alias);
    result.addAttribute(getPathAttrName(result.name), path);
  } else {
    result.addAttribute(getPathAttrName(result.name), first);

    if (mlir::succeeded(parser.parseOptionalKeyword("unqualified"))) {
      result.addAttribute(getUnqualifiedAttrName(result.name),
                          parser.getBuilder().getUnitAttr());
    } else if (mlir::succeeded(parser.parseOptionalLBrace())) {
      llvm::SmallVector<mlir::Attribute> names;

      do {
        mlir::FlatSymbolRefAttr importedName;

        if (parser.parseAttribute(importedName)) {
          return mlir::failure();
        }

        names.push_back(importedName);
      } while (mlir::succeeded(parser.parseOptionalComma()));

      if (parser.parseRBrace()) {
        return mlir::failure();
      }

      result.addAttribute(getNamesAttrName(result.name),
                          parser.getBuilder().getArrayAttr(names));
    }
  }

  return parser.parseOptionalAttrDict(result.attributes);
}

void ImportOp::print(mlir::OpAsmPrinter &printer) {
  printAccess(printer, getAccess());

  printer << " ";

  if (auto alias = getAliasAttr()) {
    printer << alias << " = ";
  }

  printer << getPathAttr();

  if (getUnqualified()) {
    printer << " unqualified";
  }

  if (auto names = getNamesAttr()) {
    printer << " {";
    llvm::interleaveComma(names, printer);
    printer << "}";
  }

  printAttributes(printer, getOperation(),
                  {getAccessAttrName(), getAliasAttrName(), getPathAttrName(),
                   getUnqualifiedAttrName(), getNamesAttrName()},
                  false);
}

mlir::LogicalResult ImportOp::verify() {
  int numForms = static_cast<int>(getAliasAttr() != nullptr) +
                 static_cast<int>(getUnqualified()) +
                 static_cast<int>(getNamesAttr() != nullptr);

  if (numForms > 1) {
    return emitOpError("an import-clause can be only one of renaming, "
                       "unqualified, or multiple definitions import");
  }

  if (auto names = getNamesAttr(); names && names.empty()) {
    return emitOpError("the list of imported definitions can't be empty");
  }

  return mlir::success();
}
} // namespace mlir::modelica

//===---------------------------------------------------------------------===//
// Modifications
//===---------------------------------------------------------------------===//

namespace mlir::modelica {
mlir::LogicalResult ModifyOp::verifyRegions() {
  if (!isModificationRegion(getOperation()->getParentRegion())) {
    return emitOpError("must be within the modification regions of the parent "
                       "operation");
  }

  return verifyModificationRegion(getOperation(), getModificationRegion());
}

mlir::LogicalResult
BindOp::verifySymbolUses(mlir::SymbolTableCollection &symbolTables) {
  mlir::Value value = getValue();
  auto variableOp = mlir::dyn_cast<VariableOp>(getOperation()->getParentOp());

  if (!value || !variableOp) {
    return mlir::success();
  }

  return verifyRecordCompatibility(getOperation(), symbolTables,
                                   variableOp.getType(), value.getType(),
                                   false);
}

mlir::LogicalResult BindOp::verify() {
  if (static_cast<bool>(getValue()) == getIsBreak()) {
    return emitOpError("must have either a value or 'break'");
  }

  if (auto variableOp =
          mlir::dyn_cast<VariableOp>(getOperation()->getParentOp())) {
    if (mlir::Value value = getValue();
        value && !isCoercibleTo(value.getType(), variableOp.getType())) {
      return emitOpError("value of type ")
             << value.getType()
             << " is not compatible with the variable type "
             << variableOp.getType();
    }

    return mlir::success();
  }

  auto componentOp = mlir::dyn_cast<ComponentOp>(getOperation()->getParentOp());

  if (!componentOp) {
    return mlir::success();
  }

  if (getOperation()->getParentRegion() != &componentOp.getModificationRegion()) {
    return emitOpError("must be within the modification region of the "
                       "component");
  }

  // The value of the declaration equation must be compatible with the type of
  // the component.
  if (mlir::Value value = getValue();
      value && !isCoercibleTo(value.getType(), componentOp.getType())) {
    return emitOpError("value of type ")
           << value.getType() << " is not compatible with the component type "
           << componentOp.getType();
  }

  return mlir::success();
}

mlir::LogicalResult DeselectConnectOp::verifyRegions() {
  auto values = getYieldedValues(getOperation(), getBodyRegion(), "body", 2, 2);

  if (mlir::failed(values)) {
    return mlir::failure();
  }

  for (mlir::Value value : *values) {
    if (mlir::failed(verifyComponentReference(getOperation(), value,
                                              "connected element"))) {
      return mlir::failure();
    }
  }

  return mlir::success();
}
} // namespace mlir::modelica

//===---------------------------------------------------------------------===//
// ExternalOp
//===---------------------------------------------------------------------===//

namespace mlir::modelica {
mlir::LogicalResult ExternalOp::verify() {
  if (!getFunction()) {
    if (getHasOutput() || !getBodyRegion().empty()) {
      return emitOpError("the output and the arguments can be specified only "
                         "together with the name of the external function");
    }

    return mlir::success();
  }

  // Call without arguments and without output.
  if (getBodyRegion().empty() && !getHasOutput()) {
    return mlir::success();
  }

  size_t minValues = getHasOutput() ? 1 : 0;
  auto values = getYieldedValues(getOperation(), getBodyRegion(), "body",
                                 minValues, std::numeric_limits<size_t>::max());

  if (mlir::failed(values)) {
    return mlir::failure();
  }

  if (getHasOutput()) {
    return verifyComponentReference(getOperation(), (*values)[0], "output");
  }

  return mlir::success();
}
} // namespace mlir::modelica

//===---------------------------------------------------------------------===//
// Utilities
//===---------------------------------------------------------------------===//

namespace {
/// Verify the values yielded by the region of a function call equation or
/// statement.
mlir::LogicalResult verifyCallArguments(mlir::Operation *op,
                                        mlir::Region &region,
                                        mlir::ArrayAttr argNames) {
  auto args = getYieldedValues(op, region, "body", 0,
                               std::numeric_limits<size_t>::max());

  if (mlir::failed(args)) {
    return mlir::failure();
  }

  if (argNames && argNames.size() > args->size()) {
    return op->emitOpError("more argument names than arguments");
  }

  return mlir::success();
}

/// Verify the sides of an equation or of an assignment. A single value of
/// the right-hand side can be implicitly converted from Integer to Real,
/// and so can the left-hand side of single equations. Outputs of function
/// calls are converted separately.
mlir::LogicalResult verifySides(mlir::Operation *op, mlir::ValueRange lhs,
                                mlir::ValueRange rhs, bool isEquation) {
  if (lhs.empty() || lhs.size() != rhs.size()) {
    return op->emitOpError("the two sides must have the same non-zero number "
                           "of values");
  }

  bool isSingle = lhs.size() == 1;

  for (auto [lhsValue, rhsValue] : llvm::zip(lhs, rhs)) {
    mlir::Type lhsType = lhsValue.getType();
    mlir::Type rhsType = rhsValue.getType();

    bool compatible = isCoercibleTo(rhsType, lhsType) ||
                      (isEquation && isSingle && isCoercibleTo(lhsType, rhsType));

    if (!compatible) {
      return op->emitOpError("incompatible types ")
             << lhsType << " and " << rhsType;
    }
  }

  return mlir::success();
}

/// Parse a for-equation or for-statement.
mlir::ParseResult parseForLoop(mlir::OpAsmParser &parser,
                               mlir::OperationState &result) {
  mlir::OpAsmParser::Argument inductionVariable;

  if (parser.parseArgument(inductionVariable, true)) {
    return mlir::failure();
  }

  mlir::Region *rangeRegion = result.addRegion();
  mlir::Region *bodyRegion = result.addRegion();

  if (mlir::failed(parser.parseOptionalKeyword("implicit"))) {
    if (parser.parseKeyword("in") || parser.parseRegion(*rangeRegion)) {
      return mlir::failure();
    }
  }

  if (parser.parseKeyword("do") ||
      parser.parseRegion(*bodyRegion, inductionVariable)) {
    return mlir::failure();
  }

  if (bodyRegion->empty()) {
    bodyRegion->emplaceBlock().addArgument(
        inductionVariable.type,
        parser.getEncodedSourceLoc(inductionVariable.ssaName.location));
  }

  return parser.parseOptionalAttrDictWithKeyword(result.attributes);
}

/// Print a for-equation or for-statement.
template <typename Op>
void printForLoop(mlir::OpAsmPrinter &printer, Op op) {
  mlir::BlockArgument inductionVariable = op.getInductionVariable();
  printer << " " << inductionVariable << " : " << inductionVariable.getType();

  if (op.hasImplicitRange()) {
    printer << " implicit";
  } else {
    printer << " in ";
    printer.printRegion(op.getRangeRegion());
  }

  printer << " do ";
  printer.printRegion(op.getBodyRegion(), false);
  printer.printOptionalAttrDictWithKeyword(op->getAttrs());
}

/// Verify a for-equation or for-statement.
template <typename Op>
mlir::LogicalResult verifyForLoop(Op op) {
  mlir::Block &body = op.getBodyRegion().front();

  if (body.getNumArguments() != 1) {
    return op.emitOpError("body must have exactly one argument, the loop "
                          "variable");
  }

  mlir::Type inductionType = body.getArgument(0).getType();

  if (op.hasImplicitRange()) {
    if (!mlir::isa<IntegerType, BooleanType, EnumerationType>(inductionType)) {
      return op.emitOpError("loop variables with implicit range must be "
                            "Integer, Boolean or enumeration scalars");
    }

    return mlir::success();
  }

  auto values = getYieldedValues(op, op.getRangeRegion(), "range", 1, 1);

  if (mlir::failed(values)) {
    return mlir::failure();
  }

  auto rangeType = mlir::dyn_cast<mlir::RankedTensorType>((*values)[0].getType());

  if (!rangeType || rangeType.getRank() != 1) {
    return op.emitOpError("range must be a vector, but got ")
           << (*values)[0].getType();
  }

  if (rangeType.getElementType() != inductionType) {
    return op.emitOpError("loop variable type ")
           << inductionType << " doesn't match the range type " << rangeType;
  }

  return mlir::success();
}

/// Verify that the region of an 'elsewhen' branch contains only the nested
/// when-equation or when-statement.
template <typename Op>
mlir::LogicalResult verifyElseWhen(mlir::Operation *op, mlir::Region &region) {
  if (region.empty()) {
    return mlir::success();
  }

  mlir::Block &block = region.front();

  if (block.getOperations().size() != 1 || !mlir::isa<Op>(block.front())) {
    return op->emitOpError("elsewhen region must contain exactly one '")
           << Op::getOperationName() << "'";
  }

  return mlir::success();
}

/// Get whether the operation is within a when-equation or when-statement,
/// excluding the case of being the 'elsewhen' branch of it.
template <typename Op>
bool isNestedInWhen(mlir::Operation *op) {
  mlir::Operation *current = op;

  while (mlir::Operation *parentOp = current->getParentOp()) {
    if (auto parentWhen = mlir::dyn_cast<Op>(parentOp)) {
      bool isElseWhen = mlir::isa<Op>(current) &&
                        current->getParentRegion() ==
                            &parentWhen.getElseWhenRegion();

      if (!isElseWhen) {
        return true;
      }
    }

    current = parentOp;
  }

  return false;
}
} // namespace

//===---------------------------------------------------------------------===//
// Equations
//===---------------------------------------------------------------------===//

namespace mlir::modelica {
mlir::LogicalResult EquationOp::verifyRegions() {
  if (!mlir::isa<EquationSidesOp>(getBodyRegion().front().getTerminator())) {
    return emitOpError("body must be terminated by 'modelica.equation_sides'");
  }

  return mlir::success();
}

mlir::LogicalResult EquationSideOp::inferReturnTypes(
    mlir::MLIRContext *context, std::optional<mlir::Location> location,
    mlir::ValueRange operands, mlir::DictionaryAttr attributes,
    mlir::OpaqueProperties properties, mlir::RegionRange regions,
    llvm::SmallVectorImpl<mlir::Type> &returnTypes) {
  returnTypes.push_back(mlir::TupleType::get(context, operands.getTypes()));
  return mlir::success();
}

mlir::LogicalResult
EquationSidesOp::verifySymbolUses(mlir::SymbolTableCollection &symbolTables) {
  for (auto [lhs, rhs] : llvm::zip(getLhsValues(), getRhsValues())) {
    if (mlir::failed(verifyRecordCompatibility(getOperation(), symbolTables,
                                               lhs.getType(), rhs.getType(),
                                               true))) {
      return mlir::failure();
    }
  }

  return mlir::success();
}

mlir::LogicalResult EquationSidesOp::verify() {
  if (!getLhs().getDefiningOp<EquationSideOp>() ||
      !getRhs().getDefiningOp<EquationSideOp>()) {
    return emitOpError("the sides must be computed by "
                       "'modelica.equation_side' operations");
  }

  return verifySides(getOperation(), getLhsValues(), getRhsValues(), true);
}

mlir::LogicalResult CallEquationOp::verifyRegions() {
  return verifyCallArguments(getOperation(), getBodyRegion(),
                             getArgNamesAttr());
}

mlir::ParseResult ForEquationOp::parse(mlir::OpAsmParser &parser,
                                       mlir::OperationState &result) {
  return parseForLoop(parser, result);
}

void ForEquationOp::print(mlir::OpAsmPrinter &printer) {
  printForLoop(printer, *this);
}

mlir::LogicalResult ForEquationOp::verifyRegions() {
  return verifyForLoop(*this);
}

mlir::LogicalResult IfEquationOp::verifyRegions() {
  return verifyCondition(getOperation(), getConditionRegion());
}

mlir::LogicalResult WhenEquationOp::verifyRegions() {
  // Restrictions on the usage of when-equations.
  if (auto section = getOperation()->getParentOfType<EquationSectionOp>();
      section && section.getInitial()) {
    return emitOpError("when-equations can't be used within initial "
                       "equations");
  }

  if (isNestedInWhen<WhenEquationOp>(getOperation())) {
    return emitOpError("when-equations can't be nested");
  }

  if (mlir::failed(verifyCondition(getOperation(), getConditionRegion(),
                                   true))) {
    return mlir::failure();
  }

  return verifyElseWhen<WhenEquationOp>(getOperation(), getElseWhenRegion());
}

mlir::LogicalResult ConnectOp::verifyRegions() {
  auto values = getYieldedValues(getOperation(), getBodyRegion(), "body", 2, 2);

  if (mlir::failed(values)) {
    return mlir::failure();
  }

  for (mlir::Value value : *values) {
    if (mlir::failed(verifyComponentReference(getOperation(), value,
                                              "connected element"))) {
      return mlir::failure();
    }
  }

  return mlir::success();
}
} // namespace mlir::modelica

//===---------------------------------------------------------------------===//
// Operators usable both as equations and as statements
//===---------------------------------------------------------------------===//

namespace mlir::modelica {
mlir::LogicalResult ReinitOp::verifyRegions() {
  auto values = getYieldedValues(getOperation(), getBodyRegion(), "body", 2, 2);

  if (mlir::failed(values)) {
    return mlir::failure();
  }

  mlir::Value variable = (*values)[0];
  mlir::Value value = (*values)[1];

  if (mlir::failed(verifyComponentReference(getOperation(), variable,
                                            "reinitialized variable"))) {
    return mlir::failure();
  }

  if (!mlir::isa<RealType>(mlir::getElementTypeOrSelf(variable.getType()))) {
    return emitOpError("reinitialized variable must be Real, but got ")
           << variable.getType();
  }

  if (!isCoercibleTo(value.getType(), variable.getType())) {
    return emitOpError("value of type ")
           << value.getType() << " is not compatible with the variable type "
           << variable.getType();
  }

  return mlir::success();
}

mlir::LogicalResult AssertOp::verifyRegions() {
  auto values = getYieldedValues(getOperation(), getBodyRegion(), "body", 2, 3);

  if (mlir::failed(values)) {
    return mlir::failure();
  }

  if (!mlir::isa<BooleanType>((*values)[0].getType())) {
    return emitOpError("condition must be a Boolean scalar");
  }

  if (!mlir::isa<StringType>((*values)[1].getType())) {
    return emitOpError("message must be a String scalar");
  }

  if (values->size() == 3 &&
      !mlir::isa<EnumerationType>((*values)[2].getType())) {
    return emitOpError("level must be an AssertionLevel value");
  }

  return mlir::success();
}

mlir::LogicalResult TerminateOp::verifyRegions() {
  auto values = getYieldedValues(getOperation(), getBodyRegion(), "body", 1, 1);

  if (mlir::failed(values)) {
    return mlir::failure();
  }

  if (!mlir::isa<StringType>((*values)[0].getType())) {
    return emitOpError("message must be a String scalar");
  }

  return mlir::success();
}
} // namespace mlir::modelica

//===---------------------------------------------------------------------===//
// Equation operators for overconstrained connections
//===---------------------------------------------------------------------===//

namespace mlir::modelica {
mlir::LogicalResult ConnectionsBranchOp::verifyRegions() {
  auto values = getYieldedValues(getOperation(), getBodyRegion(), "body", 2, 2);

  if (mlir::failed(values)) {
    return mlir::failure();
  }

  for (mlir::Value value : *values) {
    if (mlir::failed(verifyComponentReference(getOperation(), value, "node"))) {
      return mlir::failure();
    }
  }

  return mlir::success();
}

mlir::LogicalResult ConnectionsRootOp::verifyRegions() {
  auto values = getYieldedValues(getOperation(), getBodyRegion(), "body", 1, 1);

  if (mlir::failed(values)) {
    return mlir::failure();
  }

  return verifyComponentReference(getOperation(), (*values)[0], "node");
}

mlir::LogicalResult ConnectionsPotentialRootOp::verifyRegions() {
  auto values = getYieldedValues(getOperation(), getBodyRegion(), "body", 1, 2);

  if (mlir::failed(values)) {
    return mlir::failure();
  }

  if (mlir::failed(
          verifyComponentReference(getOperation(), (*values)[0], "node"))) {
    return mlir::failure();
  }

  if (values->size() == 2 && !mlir::isa<IntegerType>((*values)[1].getType())) {
    return emitOpError("priority must be an Integer scalar");
  }

  return mlir::success();
}

mlir::LogicalResult ConnectionsUniqueRootOp::verifyRegions() {
  auto values = getYieldedValues(getOperation(), getBodyRegion(), "body", 2, 2);

  if (mlir::failed(values)) {
    return mlir::failure();
  }

  if (mlir::failed(
          verifyComponentReference(getOperation(), (*values)[0], "node"))) {
    return mlir::failure();
  }

  if (!mlir::isa<StringType>((*values)[1].getType())) {
    return emitOpError("message must be a String scalar");
  }

  return mlir::success();
}
} // namespace mlir::modelica

//===---------------------------------------------------------------------===//
// Statements
//===---------------------------------------------------------------------===//

namespace mlir::modelica {
mlir::LogicalResult AssignmentOp::verifyRegions() {
  if (!mlir::isa<AssignmentSidesOp>(getBodyRegion().front().getTerminator())) {
    return emitOpError(
        "body must be terminated by 'modelica.assignment_sides'");
  }

  return mlir::success();
}

mlir::LogicalResult
AssignmentSidesOp::verifySymbolUses(mlir::SymbolTableCollection &symbolTables) {
  for (auto [destination, value] : llvm::zip(getDestinations(), getValues())) {
    if (mlir::failed(verifyRecordCompatibility(getOperation(), symbolTables,
                                               destination.getType(),
                                               value.getType(), false))) {
      return mlir::failure();
    }
  }

  return mlir::success();
}

mlir::LogicalResult AssignmentSidesOp::verify() {
  for (mlir::Value destination : getDestinations()) {
    if (mlir::failed(verifyComponentReference(getOperation(), destination,
                                              "destination", true))) {
      return mlir::failure();
    }
  }

  return verifySides(getOperation(), getDestinations(), getValues(), false);
}

mlir::LogicalResult CallStatementOp::verifyRegions() {
  return verifyCallArguments(getOperation(), getBodyRegion(),
                             getArgNamesAttr());
}

mlir::LogicalResult IfOp::verifyRegions() {
  return verifyCondition(getOperation(), getConditionRegion());
}

mlir::ParseResult ForOp::parse(mlir::OpAsmParser &parser,
                               mlir::OperationState &result) {
  return parseForLoop(parser, result);
}

void ForOp::print(mlir::OpAsmPrinter &printer) { printForLoop(printer, *this); }

mlir::LogicalResult ForOp::verifyRegions() { return verifyForLoop(*this); }

mlir::LogicalResult WhileOp::verifyRegions() {
  return verifyCondition(getOperation(), getConditionRegion());
}

mlir::LogicalResult WhenOp::verifyRegions() {
  // Restrictions on the usage of when-statements.
  mlir::Operation *parentOp = getOperation()->getParentOp();

  if (auto section = mlir::dyn_cast<AlgorithmSectionOp>(parentOp)) {
    if (section.getInitial()) {
      return emitOpError("when-statements can't be used within initial "
                         "algorithms");
    }

    if (mlir::isa<FunctionOp>(section->getParentOp())) {
      return emitOpError("when-statements can't be used within functions");
    }
  } else if (isNestedInWhen<WhenOp>(getOperation())) {
    return emitOpError("when-statements can't be nested");
  } else if (!mlir::isa<WhenOp>(parentOp)) {
    return emitOpError("when-statements can't be used within while-loops, "
                       "for-loops, or if-statements");
  }

  if (mlir::failed(verifyCondition(getOperation(), getConditionRegion(),
                                   true))) {
    return mlir::failure();
  }

  return verifyElseWhen<WhenOp>(getOperation(), getElseWhenRegion());
}

mlir::LogicalResult BreakOp::verify() {
  mlir::Operation *parentOp = getOperation()->getParentOp();

  while (parentOp && !mlir::isa<AlgorithmSectionOp>(parentOp)) {
    if (mlir::isa<ForOp, WhileOp>(parentOp)) {
      return mlir::success();
    }

    parentOp = parentOp->getParentOp();
  }

  return emitOpError("must be within a for-loop or a while-loop");
}

mlir::LogicalResult ReturnOp::verify() {
  auto algorithmOp = getOperation()->getParentOfType<AlgorithmSectionOp>();

  if (!algorithmOp || !mlir::isa<FunctionOp>(algorithmOp->getParentOp())) {
    return emitOpError("must be within the algorithm of a function");
  }

  return mlir::success();
}
} // namespace mlir::modelica

namespace {
/// Get whether the type is the type of a primitive variable.
bool isVariableType(mlir::Type type, mlir::Operation *parentOp) {
  if (auto tensorType = mlir::dyn_cast<mlir::RankedTensorType>(type)) {
    type = tensorType.getElementType();
  }

  // Records are values within functions and records.
  if (mlir::isa<ObjectType>(type)) {
    return mlir::isa<FunctionOp, RecordOp>(parentOp);
  }

  return isSimpleType(type);
}
} // namespace

//===---------------------------------------------------------------------===//
// InstanceOp
//===---------------------------------------------------------------------===//

namespace mlir::modelica {
void InstanceOp::build(mlir::OpBuilder &builder, mlir::OperationState &state,
                       llvm::StringRef name, mlir::Type type) {
  state.addAttribute(getSymNameAttrName(state.name),
                     builder.getStringAttr(name));

  state.addAttribute(getTypeAttrName(state.name), mlir::TypeAttr::get(type));

  state.addRegion()->emplaceBlock();
}

mlir::ParseResult InstanceOp::parse(mlir::OpAsmParser &parser,
                                    mlir::OperationState &result) {
  parseAccess(parser, result, getAccessAttrName(result.name));

  if (mlir::succeeded(parser.parseOptionalKeyword("expandable"))) {
    result.addAttribute(getExpandableAttrName(result.name),
                        parser.getBuilder().getUnitAttr());

    if (parser.parseKeyword("connector")) {
      return mlir::failure();
    }

    result.addAttribute(getConnectorAttrName(result.name),
                        parser.getBuilder().getUnitAttr());
  } else if (mlir::succeeded(parser.parseOptionalKeyword("connector"))) {
    result.addAttribute(getConnectorAttrName(result.name),
                        parser.getBuilder().getUnitAttr());
  }

  mlir::StringAttr name;
  mlir::Type type;

  if (parser.parseSymbolName(name, getSymNameAttrName(result.name),
                             result.attributes) ||
      parser.parseColon() || parser.parseType(type)) {
    return mlir::failure();
  }

  result.addAttribute(getTypeAttrName(result.name), mlir::TypeAttr::get(type));

  if (parseRegionWithBlock(parser, *result.addRegion())) {
    return mlir::failure();
  }

  return parser.parseOptionalAttrDictWithKeyword(result.attributes);
}

void InstanceOp::print(mlir::OpAsmPrinter &printer) {
  printAccess(printer, getAccess());

  if (getExpandable()) {
    printer << " expandable";
  }

  if (getConnector()) {
    printer << " connector";
  }

  printer << " ";
  printer.printSymbolName(getSymName());
  printer << " : " << getType() << " ";
  printer.printRegion(getBodyRegion(), false);

  printAttributes(printer, getOperation(),
                  {getSymNameAttrName(), getTypeAttrName(), getAccessAttrName(),
                   getConnectorAttrName(), getExpandableAttrName()});
}

mlir::LogicalResult InstanceOp::verify() {
  if (getExpandable() && !getConnector()) {
    return emitOpError("only instances of connectors can be expandable");
  }

  mlir::Type type = getType();

  if (auto tensorType = mlir::dyn_cast<mlir::RankedTensorType>(type)) {
    if (!tensorType.hasStaticShape()) {
      return emitOpError("arrays of instances must have a static shape");
    }

    type = tensorType.getElementType();
  }

  if (!mlir::isa<ObjectType>(type)) {
    return emitOpError("invalid instance type ") << getType();
  }

  return mlir::success();
}

llvm::ArrayRef<int64_t> InstanceOp::getShape() {
  return modelica::getShape(getType());
}
} // namespace mlir::modelica

//===---------------------------------------------------------------------===//
// VariableOp
//===---------------------------------------------------------------------===//

namespace mlir::modelica {
void VariableOp::build(mlir::OpBuilder &builder, mlir::OperationState &state,
                       llvm::StringRef name, mlir::Type type) {
  state.addAttribute(getSymNameAttrName(state.name),
                     builder.getStringAttr(name));

  state.addAttribute(getTypeAttrName(state.name), mlir::TypeAttr::get(type));
  state.addRegion();
  state.addRegion();
}

mlir::ParseResult VariableOp::parse(mlir::OpAsmParser &parser,
                                    mlir::OperationState &result) {
  parseAccess(parser, result, getAccessAttrName(result.name));

  parseOptionalEnumKeyword<ConnectorKindAttr>(
      parser, result, getConnectorKindAttrName(result.name),
      {ConnectorKind::flow, ConnectorKind::stream}, stringifyConnectorKind);

  parseOptionalEnumKeyword<VariabilityAttr>(
      parser, result, getVariabilityAttrName(result.name),
      {Variability::discrete, Variability::parameter, Variability::constant},
      stringifyVariability);

  parseOptionalEnumKeyword<CausalityAttr>(
      parser, result, getCausalityAttrName(result.name),
      {Causality::input, Causality::output}, stringifyCausality);

  mlir::StringAttr name;
  mlir::Type type;

  if (parser.parseSymbolName(name, getSymNameAttrName(result.name),
                             result.attributes) ||
      parser.parseColon() || parser.parseType(type)) {
    return mlir::failure();
  }

  result.addAttribute(getTypeAttrName(result.name), mlir::TypeAttr::get(type));

  mlir::Region *modificationRegion = result.addRegion();
  mlir::Region *dimensionsRegion = result.addRegion();

  if (parseOptionalRegion(parser, *modificationRegion)) {
    return mlir::failure();
  }

  if (mlir::succeeded(parser.parseOptionalKeyword("dims"))) {
    if (parser.parseRegion(*dimensionsRegion)) {
      return mlir::failure();
    }
  }

  return parser.parseOptionalAttrDictWithKeyword(result.attributes);
}

void VariableOp::print(mlir::OpAsmPrinter &printer) {
  printAccess(printer, getAccess());

  if (auto connectorKind = getConnectorKind()) {
    printer << " " << stringifyConnectorKind(*connectorKind);
  }

  if (auto variability = getVariability()) {
    printer << " " << stringifyVariability(*variability);
  }

  if (auto causality = getCausality()) {
    printer << " " << stringifyCausality(*causality);
  }

  printer << " ";
  printer.printSymbolName(getSymName());
  printer << " : " << getType();

  if (!getModificationRegion().empty()) {
    printer << " ";

    // The block arguments are the indices of the enclosing instances.
    printer.printRegion(getModificationRegion(),
                        getModificationRegion().getNumArguments() != 0);
  }

  printOptionalRegion(printer, getDimensionsRegion(), "dims");

  printAttributes(printer, getOperation(),
                  {getSymNameAttrName(), getTypeAttrName(),
                   getConnectorKindAttrName(), getVariabilityAttrName(),
                   getCausalityAttrName(), getAccessAttrName()});
}

mlir::LogicalResult VariableOp::verify() {
  mlir::Type type = getType();

  if (!isVariableType(type, getOperation()->getParentOp())) {
    return emitOpError("invalid variable type ") << type;
  }

  auto shape = modelica::getShape(type);
  size_t numDynamicDims = llvm::count_if(shape, mlir::ShapedType::isDynamic);

  if (numDynamicDims != 0 && !mlir::isa<FunctionOp>(getOperation()->getParentOp())) {
    return emitOpError("only the variables of functions can have dynamic "
                       "dimensions");
  }

  if (!getDimensionsRegion().empty()) {
    auto values = getYieldedValues(getOperation(), getDimensionsRegion(),
                                   "dimensions", numDynamicDims,
                                   numDynamicDims);

    if (mlir::failed(values)) {
      return mlir::failure();
    }

    for (mlir::Value value : *values) {
      if (!mlir::isa<IntegerType>(value.getType())) {
        return emitOpError("dimensions must be Integer scalars, but got ")
               << value.getType();
      }
    }
  }

  mlir::Region &modificationRegion = getModificationRegion();

  if (!modificationRegion.empty()) {
    if (modificationRegion.getNumArguments() != getNumEnclosingDimensions()) {
      return emitOpError("the modification region must have one argument for "
                         "each dimension of the enclosing instances");
    }

    for (mlir::BlockArgument argument : modificationRegion.getArguments()) {
      if (!mlir::isa<IntegerType>(argument.getType())) {
        return emitOpError("the arguments of the modification region must be "
                           "Integer scalars");
      }
    }
  }

  return verifyModificationRegion(getOperation(), modificationRegion);
}

size_t VariableOp::getNumEnclosingDimensions() {
  size_t result = 0;

  for (auto parentOp = getOperation()->getParentOfType<InstanceOp>(); parentOp;
       parentOp = parentOp->getParentOfType<InstanceOp>()) {
    result += parentOp.getShape().size();
  }

  return result;
}

mlir::Value VariableOp::getBinding() {
  if (getModificationRegion().empty()) {
    return nullptr;
  }

  for (auto bindOp : getModificationRegion().front().getOps<BindOp>()) {
    return bindOp.getValue();
  }

  return nullptr;
}

ModifyOp VariableOp::getAttributeModification(llvm::StringRef name) {
  if (getModificationRegion().empty()) {
    return nullptr;
  }

  for (auto modifyOp : getModificationRegion().front().getOps<ModifyOp>()) {
    if (modifyOp.getName().getNestedReferences().empty() &&
        modifyOp.getName().getRootReference() == name) {
      return modifyOp;
    }
  }

  return nullptr;
}
} // namespace mlir::modelica
