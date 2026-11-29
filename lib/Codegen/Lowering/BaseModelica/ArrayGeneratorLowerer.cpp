#include "marco/Codegen/Lowering/BaseModelica/ArrayGeneratorLowerer.h"

using namespace ::marco;
using namespace ::marco::codegen;
using namespace ::mlir::bmodelica;

namespace marco::codegen::lowering::bmodelica {
ArrayGeneratorLowerer::ArrayGeneratorLowerer(BridgeInterface *bridge)
    : Lowerer(bridge) {}

std::optional<Results>
ArrayGeneratorLowerer::lower(const ast::bmodelica::ArrayGenerator &array) {
  if (array.isa<ast::bmodelica::ArrayConstant>()) {
    return lower(*array.cast<ast::bmodelica::ArrayConstant>());
  } else if (array.isa<ast::bmodelica::ArrayForGenerator>()) {
    return lower(*array.cast<ast::bmodelica::ArrayForGenerator>());
  } else {
    llvm_unreachable("Unknown type of array generator");
  }
}

bool ArrayGeneratorLowerer::computeShape(
    const ast::bmodelica::ArrayGenerator &array,
    llvm::SmallVectorImpl<int64_t> &outShape) {
  if (auto constant = array.dyn_cast<ast::bmodelica::ArrayConstant>()) {
    size_t numOfChildren = constant->size();
    llvm::SmallVector<int64_t, 3> elementsShape;

    for (size_t i = 0; i < numOfChildren; ++i) {
      const ast::bmodelica::Expression *child = (*constant)[i];
      llvm::SmallVector<int64_t, 3> childShape;

      if (auto arrayChild = child->dyn_cast<ast::bmodelica::ArrayGenerator>()) {
        if (!computeShape(*arrayChild, childShape)) {
          return false;
        }
      }

      if (i == 0) {
        elementsShape = childShape;
      } else if (childShape != elementsShape) {
        mlir::emitError(loc(child->getLocation()))
            << "all the elements of an array must have the same shape";

        return false;
      }
    }

    outShape.push_back(numOfChildren);
    llvm::append_range(outShape, elementsShape);
    return true;
  }

  const auto *forGen = array.cast<ast::bmodelica::ArrayForGenerator>();
  unsigned inductions = forGen->getNumIndices();

  for (unsigned i = 0; i < inductions; i++) {
    const ast::bmodelica::ForIndex *ind = forGen->getIndex(inductions - i - 1);
    std::optional<LiteralRange> range = getLiteralRange(*ind);

    if (!range) {
      return false;
    }

    if (range->begin != 1 || range->step != 1 || range->end < 0) {
      mlir::emitError(loc(ind->getLocation()))
          << "array constructors support only ranges starting from 1 with "
             "step 1";

      return false;
    }

    outShape.push_back(range->end);
  }

  if (auto arrayChild =
          forGen->getValue()->dyn_cast<ast::bmodelica::ArrayGenerator>()) {
    return computeShape(*arrayChild, outShape);
  }

  return true;
}

std::optional<mlir::Type>
ArrayGeneratorLowerer::getElementType(mlir::Location location,
                                      llvm::ArrayRef<mlir::Value> values) {
  if (values.empty()) {
    return RealType::get(builder().getContext());
  }

  mlir::Type result = values.front().getType();

  // Records can be elements only of arrays of the same record.
  if (mlir::isa<RecordType>(result) &&
      llvm::all_of(values, [&](mlir::Value value) {
        return value.getType() == result;
      })) {
    return result;
  }

  for (mlir::Value value : values) {
    if (!mlir::bmodelica::isScalar(value.getType())) {
      mlir::emitError(location)
          << "unsupported type of array element: " << value.getType()
          << " (the elements must be scalars, or records of the same type)";

      return std::nullopt;
    }

    result = getMostGenericScalarType(result, value.getType());
  }

  return result;
}

bool ArrayGeneratorLowerer::lowerValues(
    const ast::bmodelica::Expression &array,
    llvm::SmallVectorImpl<mlir::Value> &outValues) {
  llvm::SmallVector<const ast::bmodelica::Expression *> s1;
  llvm::SmallVector<const ast::bmodelica::Expression *> s2;

  s1.push_back(&array);

  while (!s1.empty()) {
    const ast::bmodelica::Expression *node = s1.pop_back_val();

    if (auto arrayNode = node->dyn_cast<ast::bmodelica::ArrayConstant>()) {
      for (size_t i = 0, e = arrayNode->size(); i < e; ++i) {
        s1.push_back((*arrayNode)[i]);
      }
    } else if (auto arrayNode =
                   node->dyn_cast<ast::bmodelica::ArrayForGenerator>()) {
      // TODO: extend broadcast to arrays and avoid duplicating elements here
      int64_t n = 1;
      unsigned inductions = arrayNode->getNumIndices();

      for (unsigned i = 0; i < inductions; i++) {
        const ast::bmodelica::ForIndex *ind = arrayNode->getIndex(i);
        auto indOperation =
            ind->getExpression()->cast<ast::bmodelica::Operation>();

        int64_t end;

        if (indOperation->getNumOfArguments() == 2) {
          end = indOperation->getArgument(1)
                    ->cast<ast::bmodelica::Constant>()
                    ->as<int64_t>();
        } else {
          end = indOperation->getArgument(2)
                    ->cast<ast::bmodelica::Constant>()
                    ->as<int64_t>();
        }

        n = n * end;
      }

      for (unsigned i = 0; i < n; i++) {
        s1.push_back(arrayNode->getValue());
      }
    } else {
      s2.push_back(node);
    }
  }

  while (!s2.empty()) {
    const ast::bmodelica::Expression *node = s2.pop_back_val();
    auto loweredNode = lowerSingleValue(*node);
    if (!loweredNode) {
      return false;
    }
    outValues.push_back(*loweredNode);
  }

  return true;
}

std::optional<Results>
ArrayGeneratorLowerer::lower(const ast::bmodelica::ArrayConstant &array) {
  // Determine the shape.
  llvm::SmallVector<int64_t, 3> shape;
  if (!computeShape(array, shape)) {
    return std::nullopt;
  }

  // Determine the values.
  llvm::SmallVector<mlir::Value> values;
  if (!lowerValues(array, values)) {
    return std::nullopt;
  }

  std::optional<mlir::Type> elementType =
      getElementType(loc(array.getLocation()), values);

  if (!elementType) {
    return std::nullopt;
  }

  auto tensorType = mlir::RankedTensorType::get(shape, *elementType);
  mlir::Location location = loc(array.getLocation());

  mlir::Value result =
      builder().create<TensorFromElementsOp>(location, tensorType, values);

  return Reference::tensor(builder(), result);
}

std::optional<Results>
ArrayGeneratorLowerer::lower(const ast::bmodelica::ArrayForGenerator &array) {
  // Determine the shape.
  llvm::SmallVector<int64_t, 3> shape;
  if (!computeShape(array, shape)) {
    return std::nullopt;
  }

  mlir::Location location = loc(array.getLocation());
  const ast::bmodelica::Expression *topLevel = array.getValue();

  if (!topLevel->isa<ast::bmodelica::ArrayGenerator>()) {
    // Lower as a broadcast.
    auto loweredTopLevel = lowerSingleValue(*topLevel);
    if (!loweredTopLevel) {
      return std::nullopt;
    }
    mlir::Value elem = *loweredTopLevel;

    if (!getElementType(location, elem)) {
      return std::nullopt;
    }

    mlir::Value result = builder().create<TensorBroadcastOp>(
        location, mlir::RankedTensorType::get(shape, elem.getType()), elem);

    return Reference::tensor(builder(), result);
  }

  // Flatten out all values.
  llvm::SmallVector<mlir::Value> values;
  if (!lowerValues(array, values)) {
    return std::nullopt;
  }

  std::optional<mlir::Type> elementType =
      getElementType(loc(array.getLocation()), values);

  if (!elementType) {
    return std::nullopt;
  }

  auto tensorType = mlir::RankedTensorType::get(shape, *elementType);

  mlir::Value result =
      builder().create<TensorFromElementsOp>(location, tensorType, values);

  return Reference::tensor(builder(), result);
}
} // namespace marco::codegen::lowering::bmodelica
