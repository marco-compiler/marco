#include "marco/Dialect/Modelica/IR/OpUtils.h"
#include "marco/Dialect/Modelica/IR/ConstantFolding.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/TypeUtilities.h"
#include <functional>

using namespace ::mlir::modelica;

namespace {
/// Get whether a value is a component reference, that is the result of a
/// chain of 'modelica.member' and 'modelica.subscript' operations starting
/// from a 'modelica.ref'. If 'allowDerivative' is true, the chain may also be
/// the operand of a 'modelica.der' operation.
bool isComponentReference(mlir::Value value, bool allowDerivative) {
  mlir::Operation *op = value.getDefiningOp();

  while (op) {
    if (auto refOp = mlir::dyn_cast<RefOp>(op)) {
      return refOp.hasSimpleName();
    }

    if (auto memberOp = mlir::dyn_cast<MemberOp>(op)) {
      op = memberOp.getObject().getDefiningOp();
      continue;
    }

    if (auto subscriptOp = mlir::dyn_cast<SubscriptOp>(op)) {
      op = subscriptOp.getArray().getDefiningOp();
      continue;
    }

    if (auto derOp = mlir::dyn_cast<DerOp>(op); derOp && allowDerivative) {
      // Only the outermost operation can be a derivative.
      allowDerivative = false;
      op = derOp.getOperand().getDefiningOp();
      continue;
    }

    return false;
  }

  return false;
}
} // namespace

namespace mlir::modelica::detail {
mlir::FailureOr<mlir::ValueRange> getYieldedValues(mlir::Operation *op,
                                                   mlir::Region &region,
                                                   llvm::StringRef regionName,
                                                   size_t minValues,
                                                   size_t maxValues) {
  if (region.empty()) {
    return op->emitOpError() << regionName << " region must not be empty";
  }

  auto yieldOp = mlir::dyn_cast<YieldOp>(region.front().getTerminator());

  if (!yieldOp) {
    return op->emitOpError()
           << regionName << " region must be terminated by 'modelica.yield'";
  }

  size_t numValues = yieldOp.getValues().size();

  if (numValues < minValues || numValues > maxValues) {
    auto diag = op->emitOpError() << regionName << " region must yield ";

    if (minValues == maxValues) {
      diag << minValues;
    } else {
      diag << "between " << minValues << " and " << maxValues;
    }

    diag << " values, but yields " << numValues;
    return diag;
  }

  return mlir::ValueRange(yieldOp.getValues());
}

mlir::LogicalResult verifyCondition(mlir::Operation *op, mlir::Region &region,
                                    bool allowVector) {
  auto values = getYieldedValues(op, region, "condition", 1, 1);

  if (mlir::failed(values)) {
    return mlir::failure();
  }

  mlir::Type type = (*values)[0].getType();
  bool isBoolean = mlir::isa<BooleanType>(type);

  if (allowVector) {
    if (auto tensorType = mlir::dyn_cast<mlir::RankedTensorType>(type)) {
      isBoolean = tensorType.getRank() == 1 &&
                  mlir::isa<BooleanType>(tensorType.getElementType());
    }
  }

  if (!isBoolean) {
    return op->emitOpError("condition must be ")
           << (allowVector ? "a Boolean scalar or vector" : "a Boolean scalar")
           << ", but got " << type;
  }

  return mlir::success();
}

mlir::LogicalResult verifyComponentReference(mlir::Operation *op,
                                             mlir::Value value,
                                             llvm::StringRef description,
                                             bool allowDerivative) {
  if (!isComponentReference(value, allowDerivative)) {
    return op->emitOpError() << description << " must be a component reference";
  }

  return mlir::success();
}

void printAttributes(mlir::OpAsmPrinter &printer, mlir::Operation *op,
                     llvm::ArrayRef<llvm::StringRef> elidedAttrs,
                     bool withKeyword) {
  mlir::NamedAttrList attrs(op->getDiscardableAttrDictionary());

  if (auto properties = mlir::dyn_cast_or_null<mlir::DictionaryAttr>(
          op->getPropertiesAsAttribute())) {
    for (mlir::NamedAttribute attr : properties) {
      attrs.push_back(attr);
    }
  }

  if (withKeyword) {
    printer.printOptionalAttrDictWithKeyword(attrs.getAttrs(), elidedAttrs);
  } else {
    printer.printOptionalAttrDict(attrs.getAttrs(), elidedAttrs);
  }
}

mlir::ParseResult parseRegionWithBlock(mlir::OpAsmParser &parser,
                                       mlir::Region &region) {
  if (parser.parseRegion(region)) {
    return mlir::failure();
  }

  if (region.empty()) {
    region.emplaceBlock();
  }

  return mlir::success();
}

mlir::ParseResult parseOptionalRegion(mlir::OpAsmParser &parser,
                                      mlir::Region &region) {
  mlir::OptionalParseResult parseResult = parser.parseOptionalRegion(region);

  if (parseResult.has_value() && mlir::failed(*parseResult)) {
    return mlir::failure();
  }

  return mlir::success();
}

void printOptionalRegion(mlir::OpAsmPrinter &printer, mlir::Region &region,
                         llvm::StringRef keyword) {
  if (region.empty()) {
    return;
  }

  printer << " ";

  if (!keyword.empty()) {
    printer << keyword << " ";
  }

  printer.printRegion(region, false);
}

mlir::LogicalResult verifyModificationRegion(mlir::Operation *op,
                                             mlir::Region &region) {
  if (region.empty()) {
    return mlir::success();
  }

  if (llvm::count_if(region.front(), [](mlir::Operation &nested) {
        return mlir::isa<BindOp>(nested);
      }) > 1) {
    return op->emitOpError("modification can't have more than one value");
  }

  return mlir::success();
}

mlir::LogicalResult verifyRecordCompatibility(
    mlir::Operation *op, mlir::SymbolTableCollection &symbolTables,
    mlir::Type destination, mlir::Type value, bool equivalent) {
  auto moduleOp = op->getParentOfType<mlir::ModuleOp>();

  if (!moduleOp) {
    return mlir::success();
  }

  auto lookupRecord = [&](mlir::Type type) -> RecordOp {
    auto objectType =
        mlir::dyn_cast<ObjectType>(mlir::getElementTypeOrSelf(type));

    if (!objectType) {
      return nullptr;
    }

    auto recordOp = mlir::dyn_cast_or_null<RecordOp>(
        symbolTables.lookupSymbolIn(moduleOp, objectType.getClassName()));

    // The instantiated records refer to their constructors.
    if (!recordOp || !recordOp.getConstructor()) {
      return nullptr;
    }

    return recordOp;
  };

  std::function<mlir::LogicalResult(RecordOp, RecordOp)> verify =
      [&](RecordOp destinationRecord,
          RecordOp valueRecord) -> mlir::LogicalResult {
    if (destinationRecord == valueRecord) {
      return mlir::success();
    }

    for (auto [required, provider] :
         {std::pair(destinationRecord, valueRecord),
          std::pair(valueRecord, destinationRecord)}) {
      for (auto element : required.getBody()->getOps<VariableOp>()) {
        auto other = mlir::dyn_cast_or_null<VariableOp>(
            symbolTables.lookupSymbolIn(provider, element.getSymNameAttr()));

        if (!other) {
          auto diagnostic = op->emitOpError();

          if (equivalent) {
            diagnostic << "the records '" << destinationRecord.getSymName()
                       << "' and '" << valueRecord.getSymName()
                       << "' have different elements: ";
          }

          return diagnostic << "the record '" << provider.getSymName()
                            << "' has no element '" << element.getSymName()
                            << "'";
        }

        RecordOp elementRecord = lookupRecord(element.getType());
        RecordOp otherRecord = lookupRecord(other.getType());

        if (elementRecord && otherRecord &&
            mlir::failed(required == destinationRecord
                             ? verify(elementRecord, otherRecord)
                             : verify(otherRecord, elementRecord))) {
          return mlir::failure();
        }
      }

      // Records given to other ones may have more elements.
      if (!equivalent) {
        break;
      }
    }

    return mlir::success();
  };

  RecordOp destinationRecord = lookupRecord(destination);
  RecordOp valueRecord = lookupRecord(value);

  if (!destinationRecord || !valueRecord) {
    return mlir::success();
  }

  return verify(destinationRecord, valueRecord);
}
} // namespace mlir::modelica::detail

//===---------------------------------------------------------------------===//
// Type inference
//===---------------------------------------------------------------------===//

namespace mlir::modelica::detail {
std::optional<int64_t> getConstantIntegerValue(mlir::Value value) {
  mlir::Attribute attr;

  if (!mlir::matchPattern(value, mlir::m_Constant(&attr))) {
    return std::nullopt;
  }

  return getIntegerValue(attr);
}

mlir::LogicalResult checkNumOperands(std::optional<mlir::Location> location,
                                     mlir::ValueRange operands,
                                     size_t expected) {
  if (operands.size() != expected) {
    return mlir::emitOptionalError(location, "expected ", expected,
                                   " operands, but got ", operands.size());
  }

  return mlir::success();
}

int64_t getRank(mlir::Type type) {
  return static_cast<int64_t>(getShape(type).size());
}

bool hasNumericElements(mlir::Type type) {
  return isNumericType(mlir::getElementTypeOrSelf(type));
}

static bool hasBooleanElements(mlir::Type type) {
  return mlir::isa<BooleanType>(mlir::getElementTypeOrSelf(type));
}

int64_t getDimFromValue(mlir::Value value) {
  if (auto constant = getConstantIntegerValue(value);
      constant && *constant >= 0) {
    return *constant;
  }

  return mlir::ShapedType::kDynamic;
}

bool areCompatibleDims(int64_t lhs, int64_t rhs) {
  return lhs == mlir::ShapedType::kDynamic ||
         rhs == mlir::ShapedType::kDynamic || lhs == rhs;
}

int64_t mergeDims(int64_t lhs, int64_t rhs) {
  return lhs == mlir::ShapedType::kDynamic ? rhs : lhs;
}

mlir::FailureOr<llvm::SmallVector<int64_t>>
getElementwiseShape(std::optional<mlir::Location> location, mlir::Type lhs,
                    mlir::Type rhs, bool allowScalar) {
  if (allowScalar) {
    if (isScalarType(lhs)) {
      return llvm::SmallVector<int64_t>(getShape(rhs));
    }

    if (isScalarType(rhs)) {
      return llvm::SmallVector<int64_t>(getShape(lhs));
    }
  }

  if (isScalarType(lhs) != isScalarType(rhs)) {
    return mlir::emitOptionalError(
        location,
        "operands must be both scalars or both arrays, but "
        "got ",
        lhs, " and ", rhs);
  }

  auto shape = mergeShapes(getShape(lhs), getShape(rhs));

  if (!shape) {
    return mlir::emitOptionalError(
        location, "operands have incompatible shapes: ", lhs, " and ", rhs);
  }

  return *shape;
}

mlir::FailureOr<llvm::SmallVector<int64_t>>
getVectorizedShape(std::optional<mlir::Location> location,
                   mlir::TypeRange types) {
  std::optional<llvm::SmallVector<int64_t>> shape;

  for (mlir::Type type : types) {
    if (isScalarType(type)) {
      continue;
    }

    if (!shape) {
      shape = llvm::SmallVector<int64_t>(getShape(type));
      continue;
    }

    auto merged = mergeShapes(*shape, getShape(type));

    if (!merged) {
      return mlir::emitOptionalError(location,
                                     "array operands have incompatible shapes");
    }

    shape = *merged;
  }

  if (!shape) {
    return llvm::SmallVector<int64_t>();
  }

  return *shape;
}

mlir::LogicalResult
inferNumericElementwise(std::optional<mlir::Location> location,
                        mlir::ValueRange operands, bool allowScalar,
                        mlir::Type resultElementType,
                        llvm::SmallVectorImpl<mlir::Type> &results) {
  if (mlir::failed(checkNumOperands(location, operands, 2))) {
    return mlir::failure();
  }

  mlir::Type lhs = operands[0].getType();
  mlir::Type rhs = operands[1].getType();

  if (!hasNumericElements(lhs) || !hasNumericElements(rhs)) {
    return mlir::emitOptionalError(
        location, "operands must be numeric, but got ", lhs, " and ", rhs);
  }

  auto shape = getElementwiseShape(location, lhs, rhs, allowScalar);

  if (mlir::failed(shape)) {
    return mlir::failure();
  }

  if (!resultElementType) {
    resultElementType = getPromotedNumericType(mlir::getElementTypeOrSelf(lhs),
                                               mlir::getElementTypeOrSelf(rhs));
  }

  results.push_back(getValueType(*shape, resultElementType));
  return mlir::success();
}

mlir::LogicalResult
inferStringConcatenation(std::optional<mlir::Location> location, mlir::Type lhs,
                         mlir::Type rhs, bool allowScalar,
                         llvm::SmallVectorImpl<mlir::Type> &results) {
  auto shape = getElementwiseShape(location, lhs, rhs, allowScalar);

  if (mlir::failed(shape)) {
    return mlir::failure();
  }

  results.push_back(getValueType(*shape, StringType::get(lhs.getContext())));
  return mlir::success();
}

bool hasStringElements(mlir::Type type) {
  return mlir::isa<StringType>(mlir::getElementTypeOrSelf(type));
}

mlir::LogicalResult
inferNumericMap(std::optional<mlir::Location> location,
                mlir::ValueRange operands, mlir::Type resultElementType,
                llvm::SmallVectorImpl<mlir::Type> &results) {
  if (mlir::failed(checkNumOperands(location, operands, 1))) {
    return mlir::failure();
  }

  mlir::Type type = operands[0].getType();

  if (!hasNumericElements(type)) {
    return mlir::emitOptionalError(location,
                                   "operand must be numeric, but got ", type);
  }

  if (!resultElementType) {
    resultElementType = mlir::getElementTypeOrSelf(type);
  }

  results.push_back(getValueType(getShape(type), resultElementType));
  return mlir::success();
}

mlir::Type combineElementTypes(mlir::Type lhs, mlir::Type rhs) {
  if (isNumericType(lhs) && isNumericType(rhs)) {
    return getPromotedNumericType(lhs, rhs);
  }

  if (lhs == rhs) {
    return lhs;
  }

  return {};
}

mlir::LogicalResult inferBooleanBinary(
    mlir::MLIRContext *context, std::optional<mlir::Location> location,
    mlir::ValueRange operands, llvm::SmallVectorImpl<mlir::Type> &results) {
  if (mlir::failed(checkNumOperands(location, operands, 2))) {
    return mlir::failure();
  }

  mlir::Type lhs = operands[0].getType();
  mlir::Type rhs = operands[1].getType();

  if (!hasBooleanElements(lhs) || !hasBooleanElements(rhs)) {
    return mlir::emitOptionalError(
        location, "operands must be Boolean, but got ", lhs, " and ", rhs);
  }

  auto shape = getElementwiseShape(location, lhs, rhs, false);

  if (mlir::failed(shape)) {
    return mlir::failure();
  }

  results.push_back(getValueType(*shape, BooleanType::get(context)));
  return mlir::success();
}

mlir::LogicalResult inferBooleanNullary(
    mlir::MLIRContext *context, std::optional<mlir::Location> location,
    mlir::ValueRange operands, llvm::SmallVectorImpl<mlir::Type> &results) {
  if (mlir::failed(checkNumOperands(location, operands, 0))) {
    return mlir::failure();
  }

  results.push_back(BooleanType::get(context));
  return mlir::success();
}

mlir::LogicalResult inferBooleanUnary(
    mlir::MLIRContext *context, std::optional<mlir::Location> location,
    mlir::ValueRange operands, llvm::SmallVectorImpl<mlir::Type> &results) {
  if (mlir::failed(checkNumOperands(location, operands, 1))) {
    return mlir::failure();
  }

  mlir::Type type = operands[0].getType();

  if (!hasBooleanElements(type)) {
    return mlir::emitOptionalError(location,
                                   "operand must be Boolean, but got ", type);
  }

  results.push_back(type);
  return mlir::success();
}

mlir::LogicalResult inferConnectionsPredicate(
    mlir::MLIRContext *context, std::optional<mlir::Location> location,
    mlir::ValueRange operands, llvm::SmallVectorImpl<mlir::Type> &results) {
  if (mlir::failed(checkNumOperands(location, operands, 1))) {
    return mlir::failure();
  }

  results.push_back(BooleanType::get(context));
  return mlir::success();
}

mlir::LogicalResult inferIntegerFill(
    mlir::MLIRContext *context, std::optional<mlir::Location> location,
    mlir::ValueRange operands, llvm::SmallVectorImpl<mlir::Type> &results) {
  if (operands.empty()) {
    return mlir::emitOptionalError(location,
                                   "at least one dimension must be specified");
  }

  llvm::SmallVector<int64_t> shape;

  for (mlir::Value operand : operands) {
    if (!mlir::isa<IntegerType>(operand.getType())) {
      return mlir::emitOptionalError(location,
                                     "dimensions must be Integer scalars");
    }

    shape.push_back(getDimFromValue(operand));
  }

  results.push_back(
      mlir::RankedTensorType::get(shape, IntegerType::get(context)));

  return mlir::success();
}

mlir::LogicalResult inferMinMax(mlir::MLIRContext *context,
                                std::optional<mlir::Location> location,
                                mlir::ValueRange operands,
                                llvm::SmallVectorImpl<mlir::Type> &results) {
  if (mlir::failed(checkNumOperands(location, operands, 2))) {
    return mlir::failure();
  }

  mlir::Type lhs = operands[0].getType();
  mlir::Type rhs = operands[1].getType();

  mlir::Type elementType = combineElementTypes(mlir::getElementTypeOrSelf(lhs),
                                               mlir::getElementTypeOrSelf(rhs));

  // The restrictions of the reduction expressions apply also to the scalar
  // inputs.
  if (!elementType || !isSimpleType(elementType) ||
      mlir::isa<StringType>(elementType)) {
    return mlir::emitOptionalError(
        location,
        "operands must be of comparable enumeration, "
        "Boolean, Integer or Real types, but got ",
        lhs, " and ", rhs);
  }

  auto shape = getElementwiseShape(location, lhs, rhs, true);

  if (mlir::failed(shape)) {
    return mlir::failure();
  }

  results.push_back(getValueType(*shape, elementType));
  return mlir::success();
}

mlir::LogicalResult inferNumericBroadcast(
    mlir::MLIRContext *context, std::optional<mlir::Location> location,
    mlir::ValueRange operands, llvm::SmallVectorImpl<mlir::Type> &results) {
  return inferNumericElementwise(location, operands, true, nullptr, results);
}

mlir::LogicalResult inferNumericToInteger(
    mlir::MLIRContext *context, std::optional<mlir::Location> location,
    mlir::ValueRange operands, llvm::SmallVectorImpl<mlir::Type> &results) {
  return inferNumericMap(location, operands, IntegerType::get(context),
                         results);
}

mlir::LogicalResult inferNumericToReal(
    mlir::MLIRContext *context, std::optional<mlir::Location> location,
    mlir::ValueRange operands, llvm::SmallVectorImpl<mlir::Type> &results) {
  return inferNumericMap(location, operands, RealType::get(context), results);
}

mlir::LogicalResult inferNumericUnary(
    mlir::MLIRContext *context, std::optional<mlir::Location> location,
    mlir::ValueRange operands, llvm::SmallVectorImpl<mlir::Type> &results) {
  return inferNumericMap(location, operands, nullptr, results);
}

mlir::LogicalResult inferRealBroadcast(
    mlir::MLIRContext *context, std::optional<mlir::Location> location,
    mlir::ValueRange operands, llvm::SmallVectorImpl<mlir::Type> &results) {
  return inferNumericElementwise(location, operands, true,
                                 RealType::get(context), results);
}

mlir::LogicalResult inferRelational(
    mlir::MLIRContext *context, std::optional<mlir::Location> location,
    mlir::ValueRange operands, llvm::SmallVectorImpl<mlir::Type> &results) {
  if (mlir::failed(checkNumOperands(location, operands, 2))) {
    return mlir::failure();
  }

  mlir::Type lhs = operands[0].getType();
  mlir::Type rhs = operands[1].getType();

  if (!isSimpleType(lhs) || !isSimpleType(rhs) ||
      !combineElementTypes(lhs, rhs)) {
    return mlir::emitOptionalError(
        location,
        "relational operators require scalar operands of "
        "comparable simple types, but got ",
        lhs, " and ", rhs);
  }

  results.push_back(BooleanType::get(context));
  return mlir::success();
}

mlir::LogicalResult inferSameAsOperand(
    mlir::MLIRContext *context, std::optional<mlir::Location> location,
    mlir::ValueRange operands, llvm::SmallVectorImpl<mlir::Type> &results) {
  if (mlir::failed(checkNumOperands(location, operands, 1))) {
    return mlir::failure();
  }

  results.push_back(operands[0].getType());
  return mlir::success();
}
} // namespace mlir::modelica::detail
