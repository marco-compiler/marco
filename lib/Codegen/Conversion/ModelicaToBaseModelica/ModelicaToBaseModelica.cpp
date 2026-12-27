#include "marco/Codegen/Conversion/ModelicaToBaseModelica/ModelicaToBaseModelica.h"
#include "marco/Dialect/BaseModelica/IR/Dialect.h"
#include "marco/Dialect/Modelica/IR/Dialect.h"
#include "marco/Dialect/Modelica/Transforms/ExpressionInterpreter.h"
#include "marco/Dialect/Modelica/Transforms/ParameterEvaluator.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/Iterators.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "llvm/ADT/StringSet.h"
#include "llvm/ADT/TypeSwitch.h"
#include <functional>

namespace mlir {
#define GEN_PASS_DEF_MODELICATOBASEMODELICACONVERSIONPASS
#include "marco/Codegen/Conversion/Passes.h.inc"
} // namespace mlir

namespace {
/// Arithmetic progression of integers, with the last value included.
struct Progression {
  int64_t from;
  int64_t to;
  int64_t step;
};

class Converter {
public:
  explicit Converter(mlir::ModuleOp moduleOp);

  mlir::LogicalResult run();

private:
  //===-------------------------------------------------------------------===//
  // Types and attributes
  //===-------------------------------------------------------------------===//

  /// Convert a type of the Modelica dialect. Returns a null type, after
  /// emitting an error at the given location, if the type has no
  /// counterpart in Base Modelica.
  mlir::Type convertType(mlir::Type type, mlir::Location loc);

  /// Convert a literal of the Modelica dialect. Returns a null attribute,
  /// after emitting an error, in case of failure.
  mlir::TypedAttr convertAttribute(mlir::Attribute attr, mlir::Location loc);

  //===-------------------------------------------------------------------===//
  // Classes
  //===-------------------------------------------------------------------===//

  mlir::LogicalResult convertModel(mlir::modelica::ModelOp modelOp);

  mlir::LogicalResult convertFunction(mlir::modelica::FunctionOp functionOp);

  /// Convert the 'derivative' and 'inverse' annotations of a function into
  /// the attributes of the converted function.
  mlir::LogicalResult
  convertFunctionAnnotation(mlir::modelica::FunctionOp functionOp,
                            mlir::bmodelica::FunctionOp bmoFunctionOp,
                            mlir::DictionaryAttr annotation);

  /// A record nested within a record, kept as the enclosing record value and
  /// the path of the nested record.
  struct NestedRecord {
    mlir::Value record;
    std::string path;

    /// The indices of the elements of the arrays of records along the path,
    /// and the dimensions of those arrays.
    llvm::SmallVector<mlir::Value> indices;
    llvm::SmallVector<int64_t> indexedShape;
  };

  mlir::LogicalResult convertRecord(mlir::modelica::RecordOp recordOp);

  /// The primitive elements of a record, with their dotted paths and their
  /// types, including the dimensions of the enclosing arrays of records.
  void getRecordLeaves(
      mlir::Type type,
      llvm::SmallVectorImpl<std::pair<std::string, mlir::Type>> &leaves,
      llvm::StringRef prefix = "", llvm::ArrayRef<int64_t> prefixShape = {});

  /// Create the record value of a nested record.
  mlir::Value createNestedRecord(mlir::Type type, const NestedRecord &nested,
                                 mlir::Location loc);

  /// Collect the variables of a class, so that they can be referenced and
  /// evaluated.
  void collectVariables(mlir::Block &body);

  mlir::LogicalResult declareVariable(mlir::modelica::VariableOp variableOp,
                                      bool inFunction);

  /// Create the operation computing the value of a modification of a
  /// variable, that is its binding or the value of one of its attributes.
  /// The values computed in the modification region of the variable are
  /// available to the modification.
  template <typename Op, typename... Args>
  mlir::LogicalResult
  createModificationOp(mlir::modelica::VariableOp variableOp,
                       mlir::modelica::ModifyOp modifyOp, mlir::Value value,
                       Args &&...args);

  mlir::LogicalResult
  convertStartAttribute(mlir::modelica::VariableOp variableOp);

  mlir::LogicalResult convertExternal(mlir::modelica::ExternalOp externalOp,
                                      mlir::modelica::FunctionOp functionOp);

  //===-------------------------------------------------------------------===//
  // Equations
  //===-------------------------------------------------------------------===//

  mlir::LogicalResult convertEquations(mlir::Block &block);

  mlir::LogicalResult convertForEquation(mlir::modelica::ForEquationOp op);

  mlir::LogicalResult convertEquation(mlir::modelica::EquationOp op);

  //===-------------------------------------------------------------------===//
  // Statements
  //===-------------------------------------------------------------------===//

  mlir::LogicalResult convertStatements(mlir::Block &block);

  /// Convert the statements of the body of a loop, and terminate it.
  mlir::LogicalResult convertLoopBody(mlir::Location loc, mlir::Block &block);

  mlir::LogicalResult convertStatement(mlir::Operation *op);

  mlir::LogicalResult convertAssignment(mlir::modelica::AssignmentOp op);

  /// Assign a value to the component reference computed by the destination
  /// of an assignment.
  mlir::LogicalResult assign(mlir::Value destination, mlir::Value value,
                             mlir::Location loc);

  mlir::LogicalResult assignRecordElement(mlir::Value destination,
                                          mlir::Value value,
                                          mlir::Location loc);

  mlir::LogicalResult convertForStatement(mlir::modelica::ForOp op);

  mlir::LogicalResult convertAssert(mlir::modelica::AssertOp op);

  //===-------------------------------------------------------------------===//
  // Expressions
  //===-------------------------------------------------------------------===//

  /// Convert the operations of a block, except its terminator and the
  /// operations to be skipped.
  mlir::LogicalResult
  convertExpressions(mlir::Block &block,
                     const llvm::DenseSet<mlir::Operation *> &skipped = {});

  mlir::LogicalResult convertExpression(mlir::Operation *op);

  /// Convert an operation into the Base Modelica operation with the same
  /// semantics, operands and results.
  template <typename Op>
  mlir::LogicalResult convertOneToOne(mlir::Operation *op);

  /// Get the converted value of a Modelica value.
  mlir::Value lookup(mlir::Value value);

  /// Convert the values yielded by a region, after converting its operations.
  mlir::FailureOr<llvm::SmallVector<mlir::Value>>
  convertYieldedValues(mlir::Region &region);

  mlir::Value createIndex(mlir::Location loc, int64_t value);

  /// Cast a value to the given type, if needed.
  mlir::Value castTo(mlir::Value value, mlir::Type type, mlir::Location loc);

  /// Convert a scalar index to a value of type 'index'.
  mlir::Value convertScalarIndex(mlir::Value index, mlir::Location loc);

  /// Convert a vector of indices to a range.
  mlir::Value convertVectorIndex(mlir::Value index, mlir::Location loc);

  /// Convert a vector to the range iterated by a reduction or a loop,
  /// keeping the values unchanged.
  mlir::Value convertIterable(mlir::Value vector, mlir::Location loc);

  mlir::LogicalResult convertSubscript(mlir::modelica::SubscriptOp op);

  mlir::LogicalResult convertIfExpr(mlir::modelica::IfExprOp op);

  mlir::LogicalResult convertArray(mlir::modelica::ArrayOp op);

  mlir::LogicalResult convertArrayFor(mlir::modelica::ArrayForOp op);

  mlir::LogicalResult convertReduction(mlir::modelica::ReductionOp op);

  mlir::LogicalResult convertCall(mlir::modelica::CallOp op);

  /// Compute the arguments of a call to the given function, ordering the
  /// named arguments as the inputs of the function.
  mlir::FailureOr<llvm::SmallVector<mlir::Value>>
  orderCallArguments(mlir::Operation *op, mlir::SymbolRefAttr callee,
                     mlir::ValueRange args,
                     std::optional<mlir::ArrayAttr> names);

  /// Get the result types of the function with the given name.
  mlir::FailureOr<llvm::SmallVector<mlir::Type>>
  getFunctionResultTypes(mlir::SymbolRefAttr callee, mlir::Location loc);

  /// Get the elements of a value, which is either a scalar or a tensor with
  /// static shape, in row-major order.
  mlir::LogicalResult getElements(mlir::Value value, mlir::Type elementType,
                                  mlir::Location loc,
                                  llvm::SmallVectorImpl<mlir::Value> &elements);

  //===-------------------------------------------------------------------===//
  // Evaluation
  //===-------------------------------------------------------------------===//

  static std::optional<Progression>
  getProgression(llvm::ArrayRef<mlir::Attribute> values);

private:
  mlir::ModuleOp moduleOp;
  mlir::OpBuilder builder;

  /// The converted values.
  mlir::IRMapping mapping;

  /// The variables of the class being converted.
  llvm::StringMap<mlir::modelica::VariableOp> variables;

  /// The evaluator of the expressions of the class being converted, which
  /// also holds the values of the iterators of the for-equations and of the
  /// array constructors that are being unrolled.
  std::optional<mlir::modelica::ParameterEvaluator> evaluator;

  /// The functions of the module, by name.
  llvm::StringMap<mlir::modelica::FunctionOp> functions;

  /// The instantiated records, by name.
  llvm::StringMap<mlir::modelica::RecordOp> records;

  /// The instantiated records, by name of their constructor.
  llvm::StringMap<mlir::modelica::RecordOp> constructors;

  /// The records nested within records are flattened into their enclosing
  /// ones, whose components are the primitive elements, named after their
  /// dotted paths. The values of nested records are kept as the record
  /// containing them together with their path, until they are used as
  /// values.
  llvm::DenseMap<mlir::Value, NestedRecord> nestedRecords;

  /// Get an element of a nested record.
  mlir::Value getNestedElement(const NestedRecord &nested, llvm::StringRef path,
                               mlir::Type type, mlir::Location loc);
};
} // namespace

Converter::Converter(mlir::ModuleOp moduleOp)
    : moduleOp(moduleOp), builder(moduleOp.getContext()) {}

mlir::LogicalResult Converter::run() {
  llvm::SmallVector<mlir::modelica::ModelOp> modelOps;

  for (mlir::Operation &op : moduleOp.getOps()) {
    if (auto functionOp = mlir::dyn_cast<mlir::modelica::FunctionOp>(op)) {
      functions[functionOp.getSymName()] = functionOp;
    } else if (auto modelOp = mlir::dyn_cast<mlir::modelica::ModelOp>(op)) {
      modelOps.push_back(modelOp);
    }
  }

  bool failed = false;
  llvm::SmallVector<mlir::Operation *> convertedOps;

  // The instantiated records.
  for (auto recordOp : moduleOp.getOps<mlir::modelica::RecordOp>()) {
    if (auto constructor = recordOp.getConstructor()) {
      records[recordOp.getSymName()] = recordOp;
      constructors[*constructor] = recordOp;
    }
  }

  for (auto recordOp : llvm::make_early_inc_range(
           moduleOp.getOps<mlir::modelica::RecordOp>())) {
    if (recordOp.getConstructor()) {
      builder.setInsertionPoint(recordOp);
      failed |= mlir::failed(convertRecord(recordOp));
    }
  }

  for (mlir::modelica::ModelOp modelOp : modelOps) {
    builder.setInsertionPoint(modelOp);
    failed |= mlir::failed(convertModel(modelOp));
    convertedOps.push_back(builder.getInsertionPoint()->getPrevNode());
  }

  // The functions that are not called by the models have been removed
  // before the conversion.
  for (mlir::modelica::FunctionOp functionOp : llvm::make_early_inc_range(
           moduleOp.getOps<mlir::modelica::FunctionOp>())) {
    builder.setInsertionPoint(functionOp);
    failed |= mlir::failed(convertFunction(functionOp));
    convertedOps.push_back(builder.getInsertionPoint()->getPrevNode());
  }

  if (failed) {
    return mlir::failure();
  }

  // Remove the results of the conversion that turned out to be unused, such
  // as the Integer values whose computation has been recreated on indices.
  // The users are visited before the operations defining their operands.
  for (mlir::Operation *convertedOp : convertedOps) {
    convertedOp->walk<mlir::WalkOrder::PostOrder, mlir::ReverseIterator>(
        [&](mlir::Operation *op) {
          if (op != convertedOp && mlir::isOpTriviallyDead(op)) {
            op->erase();
          }
        });
  }

  // Erase the converted operations.
  for (mlir::Operation &op : llvm::make_early_inc_range(moduleOp.getOps())) {
    if (mlir::isa<mlir::modelica::ModelicaDialect>(op.getDialect())) {
      op.erase();
    }
  }

  return mlir::success();
}

//===---------------------------------------------------------------------===//
// Types and attributes
//===---------------------------------------------------------------------===//

mlir::Type Converter::convertType(mlir::Type type, mlir::Location loc) {
  mlir::MLIRContext *context = type.getContext();

  if (mlir::isa<mlir::modelica::BooleanType>(type)) {
    return mlir::bmodelica::BooleanType::get(context);
  }

  // Enumeration values are represented by their ordinal values.
  if (mlir::isa<mlir::modelica::IntegerType, mlir::modelica::EnumerationType>(
          type)) {
    return mlir::bmodelica::IntegerType::get(context);
  }

  if (mlir::isa<mlir::modelica::RealType>(type)) {
    return mlir::bmodelica::RealType::get(context);
  }

  if (mlir::isa<mlir::IndexType>(type)) {
    return type;
  }

  if (auto tensorType = mlir::dyn_cast<mlir::RankedTensorType>(type)) {
    mlir::Type elementType = convertType(tensorType.getElementType(), loc);

    if (!elementType) {
      return nullptr;
    }

    return tensorType.clone(elementType);
  }

  // Objects of instantiated records.
  if (auto objectType = mlir::dyn_cast<mlir::modelica::ObjectType>(type)) {
    if (records.contains(
            objectType.getClassName().getRootReference().getValue())) {
      return mlir::bmodelica::RecordType::get(context,
                                              objectType.getClassName());
    }

    mlir::emitError(loc) << "objects of type " << type
                         << " can't be used as values";

    return nullptr;
  }

  if (mlir::isa<mlir::modelica::StringType>(type)) {
    mlir::emitError(loc) << "String values are not supported";
  } else {
    mlir::emitError(loc) << "type " << type << " is not supported";
  }

  return nullptr;
}

mlir::TypedAttr Converter::convertAttribute(mlir::Attribute attr,
                                            mlir::Location loc) {
  mlir::MLIRContext *context = attr.getContext();

  if (auto boolAttr = mlir::dyn_cast<mlir::modelica::BooleanAttr>(attr)) {
    return mlir::bmodelica::BooleanAttr::get(context, boolAttr.getValue());
  }

  if (auto intAttr = mlir::dyn_cast<mlir::modelica::IntegerAttr>(attr)) {
    return mlir::bmodelica::IntegerAttr::get(context, intAttr.getValue());
  }

  if (auto realAttr = mlir::dyn_cast<mlir::modelica::RealAttr>(attr)) {
    return mlir::bmodelica::RealAttr::get(
        context, realAttr.getValue().convertToDouble());
  }

  if (auto enumAttr = mlir::dyn_cast<mlir::modelica::EnumLiteralAttr>(attr)) {
    return mlir::bmodelica::IntegerAttr::get(context, enumAttr.getOrdinal());
  }

  if (auto indexAttr = mlir::dyn_cast<mlir::IntegerAttr>(attr);
      indexAttr && mlir::isa<mlir::IndexType>(indexAttr.getType())) {
    return indexAttr;
  }

  if (auto arrayAttr = mlir::dyn_cast<mlir::modelica::ArrayValueAttr>(attr)) {
    auto tensorType = mlir::dyn_cast_or_null<mlir::RankedTensorType>(
        convertType(arrayAttr.getType(), loc));

    if (!tensorType) {
      return nullptr;
    }

    mlir::Type elementType = tensorType.getElementType();

    if (mlir::isa<mlir::bmodelica::BooleanType>(elementType)) {
      llvm::SmallVector<bool> values;

      for (mlir::Attribute element : arrayAttr.getElements()) {
        values.push_back(
            mlir::cast<mlir::modelica::BooleanAttr>(element).getValue());
      }

      return mlir::bmodelica::DenseBooleanElementsAttr::get(tensorType, values);
    }

    if (mlir::isa<mlir::bmodelica::IntegerType>(elementType)) {
      llvm::SmallVector<int64_t> values;

      for (mlir::Attribute element : arrayAttr.getElements()) {
        if (auto enumAttr =
                mlir::dyn_cast<mlir::modelica::EnumLiteralAttr>(element)) {
          values.push_back(enumAttr.getOrdinal());
        } else {
          values.push_back(
              mlir::cast<mlir::modelica::IntegerAttr>(element).getValue());
        }
      }

      return mlir::bmodelica::DenseIntegerElementsAttr::get(tensorType, values);
    }

    llvm::SmallVector<double> values;

    for (mlir::Attribute element : arrayAttr.getElements()) {
      if (auto intAttr = mlir::dyn_cast<mlir::modelica::IntegerAttr>(element)) {
        values.push_back(static_cast<double>(intAttr.getValue()));
      } else {
        values.push_back(mlir::cast<mlir::modelica::RealAttr>(element)
                             .getValue()
                             .convertToDouble());
      }
    }

    return mlir::bmodelica::DenseRealElementsAttr::get(tensorType, values);
  }

  if (mlir::isa<mlir::modelica::StringValueAttr>(attr)) {
    mlir::emitError(loc) << "String values are not supported";
  } else {
    mlir::emitError(loc) << "literal " << attr << " is not supported";
  }

  return nullptr;
}

//===---------------------------------------------------------------------===//
// Classes
//===---------------------------------------------------------------------===//

void Converter::collectVariables(mlir::Block &body) {
  variables.clear();
  evaluator.emplace(body);

  for (auto variableOp : body.getOps<mlir::modelica::VariableOp>()) {
    variables[variableOp.getSymName()] = variableOp;
  }
}

mlir::LogicalResult Converter::convertModel(mlir::modelica::ModelOp modelOp) {
  for (mlir::Operation &op : modelOp.getBody()->getOperations()) {
    if (mlir::isa<mlir::modelica::InstanceOp>(op)) {
      return mlir::emitError(op.getLoc())
             << "the model must be flattened before being converted to "
                "Base Modelica";
    }
  }

  collectVariables(*modelOp.getBody());

  auto bmoModelOp = builder.create<mlir::bmodelica::ModelOp>(
      modelOp.getLoc(), modelOp.getSymName());

  mlir::OpBuilder::InsertionGuard guard(builder);
  builder.setInsertionPointToStart(
      builder.createBlock(&bmoModelOp.getBodyRegion()));

  bool failed = false;
  auto variableOps =
      llvm::to_vector(modelOp.getBody()->getOps<mlir::modelica::VariableOp>());

  // The String variables of models, such as the names of files, are not
  // supported by Base Modelica. They are dropped, and their usages are
  // reported as errors.
  llvm::erase_if(variableOps, [](mlir::modelica::VariableOp variableOp) {
    return mlir::isa<mlir::modelica::StringType>(
        mlir::getElementTypeOrSelf(variableOp.getType()));
  });

  for (mlir::modelica::VariableOp variableOp : variableOps) {
    failed |= mlir::failed(declareVariable(variableOp, false));
  }

  if (failed) {
    return mlir::failure();
  }

  // Binding equations and start values.
  for (mlir::modelica::VariableOp variableOp : variableOps) {
    if (mlir::Value binding = variableOp.getBinding()) {
      failed |=
          mlir::failed(createModificationOp<mlir::bmodelica::BindingEquationOp>(
              variableOp, nullptr, binding, variableOp.getSymName()));
    }

    failed |= mlir::failed(convertStartAttribute(variableOp));
  }

  // Equations and algorithms.
  for (mlir::Operation &op : modelOp.getBody()->getOperations()) {
    if (auto sectionOp =
            mlir::dyn_cast<mlir::modelica::EquationSectionOp>(op)) {
      mlir::OpBuilder::InsertionGuard sectionGuard(builder);

      if (sectionOp.getInitial()) {
        auto initialOp =
            builder.create<mlir::bmodelica::InitialOp>(sectionOp.getLoc());
        builder.setInsertionPointToStart(
            builder.createBlock(&initialOp.getBodyRegion()));
      } else {
        auto dynamicOp =
            builder.create<mlir::bmodelica::DynamicOp>(sectionOp.getLoc());
        builder.setInsertionPointToStart(
            builder.createBlock(&dynamicOp.getBodyRegion()));
      }

      failed |=
          mlir::failed(convertEquations(sectionOp.getBodyRegion().front()));
      continue;
    }

    if (auto sectionOp =
            mlir::dyn_cast<mlir::modelica::AlgorithmSectionOp>(op)) {
      mlir::OpBuilder::InsertionGuard sectionGuard(builder);

      if (sectionOp.getInitial()) {
        auto initialOp =
            builder.create<mlir::bmodelica::InitialOp>(sectionOp.getLoc());
        builder.setInsertionPointToStart(
            builder.createBlock(&initialOp.getBodyRegion()));
      } else {
        auto dynamicOp =
            builder.create<mlir::bmodelica::DynamicOp>(sectionOp.getLoc());
        builder.setInsertionPointToStart(
            builder.createBlock(&dynamicOp.getBodyRegion()));
      }

      auto algorithmOp =
          builder.create<mlir::bmodelica::AlgorithmOp>(sectionOp.getLoc());
      builder.setInsertionPointToStart(
          builder.createBlock(&algorithmOp.getBodyRegion()));

      failed |=
          mlir::failed(convertStatements(sectionOp.getBodyRegion().front()));
    }
  }

  return mlir::success(!failed);
}

mlir::LogicalResult
Converter::convertRecord(mlir::modelica::RecordOp recordOp) {
  auto bmoRecordOp = builder.create<mlir::bmodelica::RecordOp>(
      recordOp.getLoc(), recordOp.getSymName());

  mlir::OpBuilder::InsertionGuard guard(builder);
  builder.setInsertionPointToStart(
      builder.createBlock(&bmoRecordOp.getBodyRegion()));

  llvm::SmallVector<std::pair<std::string, mlir::Type>> leaves;

  getRecordLeaves(
      mlir::modelica::ObjectType::get(builder.getContext(),
                                      mlir::FlatSymbolRefAttr::get(recordOp)),
      leaves);

  for (const auto &[path, type] : leaves) {
    mlir::Type converted = convertType(type, recordOp.getLoc());

    if (!converted) {
      return mlir::failure();
    }

    llvm::SmallVector<int64_t> shape;
    mlir::Type elementType = converted;

    if (auto tensorType = mlir::dyn_cast<mlir::RankedTensorType>(converted)) {
      llvm::append_range(shape, tensorType.getShape());
      elementType = tensorType.getElementType();
    }

    builder.create<mlir::bmodelica::VariableOp>(
        recordOp.getLoc(), path,
        mlir::bmodelica::VariableType::get(
            shape, elementType, mlir::bmodelica::VariabilityProperty::none,
            mlir::bmodelica::IOProperty::none),
        llvm::ArrayRef<mlir::bmodelica::DimensionConstraint>());
  }

  return mlir::success();
}

void Converter::getRecordLeaves(
    mlir::Type type,
    llvm::SmallVectorImpl<std::pair<std::string, mlir::Type>> &leaves,
    llvm::StringRef prefix, llvm::ArrayRef<int64_t> prefixShape) {
  auto objectType =
      mlir::cast<mlir::modelica::ObjectType>(mlir::getElementTypeOrSelf(type));

  mlir::modelica::RecordOp recordOp =
      records.lookup(objectType.getClassName().getRootReference().getValue());

  for (auto element :
       recordOp.getBody()->getOps<mlir::modelica::VariableOp>()) {
    std::string path = prefix.empty()
                           ? element.getSymName().str()
                           : (prefix + "." + element.getSymName()).str();

    llvm::SmallVector<int64_t> shape(prefixShape);
    llvm::append_range(shape, mlir::modelica::getShape(element.getType()));
    mlir::Type elementType = mlir::getElementTypeOrSelf(element.getType());

    if (mlir::isa<mlir::modelica::ObjectType>(elementType)) {
      getRecordLeaves(elementType, leaves, path, shape);
    } else {
      leaves.emplace_back(path,
                          mlir::modelica::getValueType(shape, elementType));
    }
  }
}

mlir::Value Converter::getNestedElement(const NestedRecord &nested,
                                        llvm::StringRef path, mlir::Type type,
                                        mlir::Location loc) {
  // The element has the dimensions of the arrays of records along the path,
  // whose elements are then selected.
  llvm::SmallVector<int64_t> shape(nested.indexedShape);
  llvm::append_range(shape, mlir::modelica::getShape(type));

  mlir::Type elementType = convertType(
      mlir::modelica::getValueType(shape, mlir::getElementTypeOrSelf(type)),
      loc);

  mlir::Type resultType = convertType(type, loc);

  if (!elementType || !resultType) {
    return nullptr;
  }

  mlir::Value element = builder.create<mlir::bmodelica::ComponentGetOp>(
      loc, elementType, nested.record,
      builder.getStringAttr((nested.path + "." + path).str()));

  if (nested.indices.empty()) {
    return element;
  }

  if (!mlir::isa<mlir::RankedTensorType>(resultType)) {
    return builder.create<mlir::bmodelica::TensorExtractOp>(loc, element,
                                                            nested.indices);
  }

  return builder.create<mlir::bmodelica::TensorViewOp>(loc, resultType, element,
                                                       nested.indices);
}

mlir::Value Converter::createNestedRecord(mlir::Type type,
                                          const NestedRecord &nested,
                                          mlir::Location loc) {
  // Arrays of records are built element by element.
  if (llvm::ArrayRef<int64_t> shape = mlir::modelica::getShape(type);
      !shape.empty()) {
    if (mlir::ShapedType::isDynamicShape(shape)) {
      mlir::emitError(loc) << "arrays of records within records must have "
                              "dimensions known at compile time";

      return nullptr;
    }

    mlir::Type arrayType = convertType(type, loc);

    if (!arrayType) {
      return nullptr;
    }

    mlir::Type elementType = mlir::getElementTypeOrSelf(type);
    llvm::SmallVector<int64_t> position(shape.size(), 0);
    llvm::SmallVector<mlir::Value> elements;
    int64_t numElements = mlir::ShapedType::getNumElements(shape);

    for (int64_t i = 0; i < numElements; ++i) {
      NestedRecord element = nested;

      for (int64_t index : position) {
        element.indices.push_back(createIndex(loc, index));
      }

      llvm::append_range(element.indexedShape, shape);
      mlir::Value value = createNestedRecord(elementType, element, loc);

      if (!value) {
        return nullptr;
      }

      elements.push_back(value);

      // Advance the position in row-major order.
      for (size_t dim = shape.size(); dim-- > 0;) {
        if (++position[dim] < shape[dim]) {
          break;
        }

        position[dim] = 0;
      }
    }

    return builder.create<mlir::bmodelica::TensorFromElementsOp>(loc, arrayType,
                                                                 elements);
  }

  llvm::SmallVector<std::pair<std::string, mlir::Type>> leaves;
  getRecordLeaves(type, leaves);
  llvm::SmallVector<mlir::Value> values;

  for (const auto &[leafPath, leafType] : leaves) {
    mlir::Value value = getNestedElement(nested, leafPath, leafType, loc);

    if (!value) {
      return nullptr;
    }

    values.push_back(value);
  }

  mlir::Type recordType = convertType(type, loc);

  if (!recordType) {
    return nullptr;
  }

  return builder.create<mlir::bmodelica::RecordCreateOp>(loc, recordType,
                                                         values);
}

mlir::LogicalResult
Converter::convertFunctionAnnotation(mlir::modelica::FunctionOp functionOp,
                                     mlir::bmodelica::FunctionOp bmoFunctionOp,
                                     mlir::DictionaryAttr annotation) {
  mlir::MLIRContext *context = builder.getContext();

  // derivative = f, or derivative(order = n) = f.
  if (mlir::Attribute derivative = annotation.get("derivative")) {
    auto dictionary = mlir::dyn_cast<mlir::DictionaryAttr>(derivative);
    auto name = mlir::dyn_cast<mlir::FlatSymbolRefAttr>(
        dictionary ? dictionary.get("$value") : derivative);

    if (!name) {
      return mlir::emitError(functionOp.getLoc())
             << "the derivative must be the name of a function";
    }

    uint64_t order = 1;

    if (dictionary) {
      if (auto orderAttr = dictionary.getAs<mlir::IntegerAttr>("order")) {
        order = orderAttr.getInt();
      }
    }

    bmoFunctionOp.setDerivativeAttr(
        mlir::bmodelica::FunctionDerivativeAttr::get(context, name.getValue(),
                                                     order));
  }

  // inverse(u = f(...), ...): the arguments are identified by their
  // positions among the inputs followed by the outputs.
  if (auto inverse = annotation.getAs<mlir::DictionaryAttr>("inverse")) {
    llvm::StringMap<unsigned> indices;
    llvm::SmallVector<llvm::StringRef> outputs;

    for (auto variableOp :
         functionOp.getBody()->getOps<mlir::modelica::VariableOp>()) {
      if (variableOp.getCausality() == mlir::modelica::Causality::input) {
        indices.try_emplace(variableOp.getSymName(), indices.size());
      } else if (variableOp.getCausality() ==
                 mlir::modelica::Causality::output) {
        outputs.push_back(variableOp.getSymName());
      }
    }

    for (llvm::StringRef output : outputs) {
      indices.try_emplace(output, indices.size());
    }

    mlir::bmodelica::InverseFunctionsMap map;
    llvm::SmallVector<llvm::SmallVector<unsigned>> permutations;

    for (mlir::NamedAttribute entry : inverse) {
      auto call = mlir::dyn_cast<mlir::DictionaryAttr>(entry.getValue());
      auto callee =
          call ? call.getAs<mlir::FlatSymbolRefAttr>("$call") : nullptr;
      auto inverted = indices.find(entry.getName().getValue());

      if (!callee || inverted == indices.end()) {
        return mlir::emitError(functionOp.getLoc())
               << "invalid inverse of '" << entry.getName().getValue() << "'";
      }

      llvm::SmallVector<unsigned> &permutation = permutations.emplace_back();

      if (auto args = call.getAs<mlir::ArrayAttr>("$args")) {
        for (mlir::Attribute arg : args) {
          auto argName = mlir::dyn_cast<mlir::FlatSymbolRefAttr>(arg);
          auto it = argName ? indices.find(argName.getValue()) : indices.end();

          if (it == indices.end()) {
            return mlir::emitError(functionOp.getLoc())
                   << "the arguments of an inverse must be inputs or outputs "
                      "of the function";
          }

          permutation.push_back(it->second);
        }
      }

      map[inverted->second] = std::make_pair(
          callee.getValue(), llvm::ArrayRef<unsigned>(permutation));
    }

    if (!map.empty()) {
      bmoFunctionOp->setAttr(
          "inverse", mlir::bmodelica::InverseFunctionsAttr::get(context, map));
    }
  }

  return mlir::success();
}

mlir::LogicalResult
Converter::convertFunction(mlir::modelica::FunctionOp functionOp) {
  // Partial derivatives of functions.
  if (mlir::SymbolRefAttr derivativeOf = functionOp.getDerivativeOfAttr()) {
    llvm::SmallVector<mlir::Attribute> independentVars(
        functionOp.getDerivativeArgsAttr().getValue());

    builder.create<mlir::bmodelica::DerFunctionOp>(
        functionOp.getLoc(), functionOp.getSymName(), derivativeOf,
        builder.getArrayAttr(independentVars));

    return mlir::success();
  }

  collectVariables(*functionOp.getBody());

  auto bmoFunctionOp = builder.create<mlir::bmodelica::FunctionOp>(
      functionOp.getLoc(), functionOp.getSymName());

  if (mlir::DictionaryAttr annotation = functionOp.getAnnotationAttr()) {
    if (auto inlineAttr = annotation.getAs<mlir::BoolAttr>("Inline");
        inlineAttr && inlineAttr.getValue()) {
      bmoFunctionOp->setAttr("inline", builder.getBoolAttr(true));
    }

    if (mlir::failed(
            convertFunctionAnnotation(functionOp, bmoFunctionOp, annotation))) {
      return mlir::failure();
    }
  }

  mlir::OpBuilder::InsertionGuard guard(builder);
  builder.setInsertionPointToStart(
      builder.createBlock(&bmoFunctionOp.getBodyRegion()));

  bool failed = false;
  auto variableOps = llvm::to_vector(
      functionOp.getBody()->getOps<mlir::modelica::VariableOp>());

  for (mlir::modelica::VariableOp variableOp : variableOps) {
    failed |= mlir::failed(declareVariable(variableOp, true));
  }

  if (failed) {
    return mlir::failure();
  }

  // The declaration equations are the default values of the variables, which
  // are computed in the order of their dependencies.
  for (mlir::modelica::VariableOp variableOp : variableOps) {
    if (mlir::Value binding = variableOp.getBinding()) {
      failed |= mlir::failed(createModificationOp<mlir::bmodelica::DefaultOp>(
          variableOp, nullptr, binding, variableOp.getSymName()));
    }
  }

  if (failed) {
    return mlir::failure();
  }

  // The constructors of the records create the record from the values of
  // its elements.
  if (auto it = constructors.find(functionOp.getSymName());
      it != constructors.end()) {
    mlir::modelica::RecordOp recordOp = it->second;
    mlir::Location loc = functionOp.getLoc();
    auto algorithmOp = builder.create<mlir::bmodelica::AlgorithmOp>(loc);

    mlir::OpBuilder::InsertionGuard algorithmGuard(builder);
    builder.setInsertionPointToStart(
        builder.createBlock(&algorithmOp.getBodyRegion()));

    llvm::SmallVector<mlir::Value> values;
    mlir::modelica::VariableOp resultOp;

    for (mlir::modelica::VariableOp variableOp : variableOps) {
      if (variableOp.getCausality() == mlir::modelica::Causality::output) {
        resultOp = variableOp;
      }
    }

    for (auto element :
         recordOp.getBody()->getOps<mlir::modelica::VariableOp>()) {
      mlir::Type type = convertType(element.getType(), loc);

      if (!type) {
        return mlir::failure();
      }

      mlir::Value value = builder.create<mlir::bmodelica::VariableGetOp>(
          loc, type, element.getSymName());

      if (!mlir::isa<mlir::modelica::ObjectType>(
              mlir::getElementTypeOrSelf(element.getType()))) {
        values.push_back(value);
        continue;
      }

      // The elements of the nested records, having the dimensions of the
      // arrays of records.
      llvm::SmallVector<std::pair<std::string, mlir::Type>> leaves;
      getRecordLeaves(element.getType(), leaves, "",
                      mlir::modelica::getShape(element.getType()));

      for (const auto &[leafPath, leafType] : leaves) {
        mlir::Type converted = convertType(leafType, loc);

        if (!converted) {
          return mlir::failure();
        }

        values.push_back(builder.create<mlir::bmodelica::ComponentGetOp>(
            loc, converted, value, builder.getStringAttr(leafPath)));
      }
    }

    mlir::Type recordType = convertType(resultOp.getType(), loc);

    if (!recordType) {
      return mlir::failure();
    }

    mlir::Value record = builder.create<mlir::bmodelica::RecordCreateOp>(
        loc, recordType, values);

    builder.create<mlir::bmodelica::VariableSetOp>(
        loc, resultOp.getSymNameAttr(), mlir::ValueRange(), record);

    return mlir::success();
  }

  for (mlir::Operation &op : functionOp.getBody()->getOperations()) {
    if (auto sectionOp =
            mlir::dyn_cast<mlir::modelica::AlgorithmSectionOp>(op)) {
      mlir::OpBuilder::InsertionGuard sectionGuard(builder);
      auto algorithmOp =
          builder.create<mlir::bmodelica::AlgorithmOp>(sectionOp.getLoc());
      builder.setInsertionPointToStart(
          builder.createBlock(&algorithmOp.getBodyRegion()));

      failed |=
          mlir::failed(convertStatements(sectionOp.getBodyRegion().front()));
    } else if (auto externalOp =
                   mlir::dyn_cast<mlir::modelica::ExternalOp>(op)) {
      failed |= mlir::failed(convertExternal(externalOp, functionOp));
    }
  }

  return mlir::success(!failed);
}

mlir::LogicalResult
Converter::declareVariable(mlir::modelica::VariableOp variableOp,
                           bool inFunction) {
  mlir::Location loc = variableOp.getLoc();
  mlir::Type type = convertType(variableOp.getType(), loc);

  if (!type) {
    return mlir::failure();
  }

  llvm::SmallVector<int64_t> shape;
  mlir::Type elementType = type;

  if (auto tensorType = mlir::dyn_cast<mlir::RankedTensorType>(type)) {
    llvm::append_range(shape, tensorType.getShape());
    elementType = tensorType.getElementType();
  }

  auto variability = mlir::bmodelica::VariabilityProperty::none;

  if (auto value = variableOp.getVariability()) {
    switch (*value) {
    case mlir::modelica::Variability::discrete:
      variability = mlir::bmodelica::VariabilityProperty::discrete;
      break;
    case mlir::modelica::Variability::parameter:
      variability = mlir::bmodelica::VariabilityProperty::parameter;
      break;
    case mlir::modelica::Variability::constant:
      variability = mlir::bmodelica::VariabilityProperty::constant;
      break;
    }
  }

  auto causality = mlir::bmodelica::IOProperty::none;

  if (auto value = variableOp.getCausality()) {
    causality = *value == mlir::modelica::Causality::input
                    ? mlir::bmodelica::IOProperty::input
                    : mlir::bmodelica::IOProperty::output;
  }

  auto variableType = mlir::bmodelica::VariableType::get(
      shape, elementType, variability, causality);

  // The dynamic dimensions of the variables of functions are either computed
  // by the dimensions region, or determined by the value of the variable.
  llvm::SmallVector<mlir::bmodelica::DimensionConstraint> constraints;
  mlir::Region &dimensionsRegion = variableOp.getDimensionsRegion();
  bool fixedDimensions = !dimensionsRegion.empty();

  for (int64_t size : shape) {
    if (size == mlir::ShapedType::kDynamic) {
      constraints.push_back(fixedDimensions
                                ? mlir::bmodelica::DimensionConstraint::Fixed
                                : mlir::bmodelica::DimensionConstraint::Free);
    }
  }

  if (!inFunction && !constraints.empty()) {
    return mlir::emitError(variableOp.getLoc())
           << "the dimensions of the variables of models must be known at "
              "compile time";
  }

  auto bmoVariableOp = builder.create<mlir::bmodelica::VariableOp>(
      loc, variableOp.getSymName(), variableType, constraints);

  if (fixedDimensions) {
    mlir::OpBuilder::InsertionGuard guard(builder);
    builder.setInsertionPointToStart(
        builder.createBlock(&bmoVariableOp.getConstraintsRegion()));

    auto sizes = convertYieldedValues(dimensionsRegion);

    if (mlir::failed(sizes)) {
      return mlir::failure();
    }

    llvm::SmallVector<mlir::Value> indices;

    for (mlir::Value size : *sizes) {
      indices.push_back(castTo(size, builder.getIndexType(), loc));
    }

    builder.create<mlir::bmodelica::YieldOp>(loc, indices);
  }

  return mlir::success();
}

template <typename Op, typename... Args>
mlir::LogicalResult
Converter::createModificationOp(mlir::modelica::VariableOp variableOp,
                                mlir::modelica::ModifyOp modifyOp,
                                mlir::Value value, Args &&...args) {
  mlir::Location loc = value.getLoc();
  auto op = builder.create<Op>(loc, std::forward<Args>(args)...);

  mlir::OpBuilder::InsertionGuard guard(builder);
  mlir::Block *body = builder.createBlock(&op.getBodyRegion());
  builder.setInsertionPointToStart(body);

  // Within the flat models, the modification regions have no arguments.
  mlir::Block &modificationBlock = variableOp.getModificationRegion().front();

  if (modificationBlock.getNumArguments() != 0) {
    return mlir::emitError(variableOp.getLoc())
           << "the model must be flattened before being converted to "
              "Base Modelica";
  }

  llvm::DenseSet<mlir::Operation *> skipped;

  for (mlir::Operation &nestedOp : modificationBlock) {
    if (mlir::isa<mlir::modelica::ModifyOp, mlir::modelica::BindOp>(nestedOp)) {
      skipped.insert(&nestedOp);
    }
  }

  if (mlir::failed(convertExpressions(modificationBlock, skipped))) {
    return mlir::failure();
  }

  if (modifyOp) {
    mlir::Block &modifyBlock = modifyOp.getModificationRegion().front();
    llvm::DenseSet<mlir::Operation *> modifySkipped;

    for (mlir::Operation &nestedOp : modifyBlock) {
      if (mlir::isa<mlir::modelica::ModifyOp, mlir::modelica::BindOp>(
              nestedOp)) {
        modifySkipped.insert(&nestedOp);
      }
    }

    if (mlir::failed(convertExpressions(modifyBlock, modifySkipped))) {
      return mlir::failure();
    }
  }

  mlir::Value result = lookup(value);

  if (!result) {
    return mlir::failure();
  }

  builder.create<mlir::bmodelica::YieldOp>(loc, result);

  // Remove the operations computing the values of other modifications.
  for (mlir::Operation &nestedOp :
       llvm::make_early_inc_range(llvm::reverse(*body))) {
    if (mlir::isOpTriviallyDead(&nestedOp)) {
      nestedOp.erase();
    }
  }

  return mlir::success();
}

static mlir::Value getModificationValue(mlir::modelica::ModifyOp modifyOp) {
  if (!modifyOp || modifyOp.getModificationRegion().empty()) {
    return nullptr;
  }

  for (auto bindOp : modifyOp.getModificationRegion()
                         .front()
                         .getOps<mlir::modelica::BindOp>()) {
    return bindOp.getValue();
  }

  return nullptr;
}

mlir::LogicalResult
Converter::convertStartAttribute(mlir::modelica::VariableOp variableOp) {
  mlir::modelica::ModifyOp startOp =
      variableOp.getAttributeModification("start");
  mlir::Value start = getModificationValue(startOp);

  if (!start) {
    return mlir::success();
  }

  // The 'fixed' attribute is true by default only for parameters and
  // constants, whose start value is relevant only if they
  // have no binding.
  bool fixed =
      variableOp.getVariability() &&
      *variableOp.getVariability() != mlir::modelica::Variability::discrete;

  if (fixed && variableOp.getBinding()) {
    return mlir::success();
  }

  if (mlir::Value fixedValue =
          getModificationValue(variableOp.getAttributeModification("fixed"))) {
    auto fixedAttr = mlir::dyn_cast_or_null<mlir::modelica::BooleanAttr>(
        evaluator->evaluate(fixedValue));

    if (!fixedAttr) {
      return mlir::emitError(variableOp.getLoc())
             << "the 'fixed' attribute must be known at compile time";
    }

    fixed = fixedAttr.getValue();
  }

  bool each = mlir::isa<mlir::RankedTensorType>(variableOp.getType()) &&
              !mlir::isa<mlir::RankedTensorType>(start.getType());

  return createModificationOp<mlir::bmodelica::StartOp>(
      variableOp, startOp, start,
      mlir::FlatSymbolRefAttr::get(variableOp.getSymNameAttr()), fixed, each);
}

mlir::LogicalResult
Converter::convertExternal(mlir::modelica::ExternalOp externalOp,
                           mlir::modelica::FunctionOp functionOp) {
  mlir::Location loc = externalOp.getLoc();
  llvm::StringRef language = externalOp.getLanguage();

  if (language != "C" && language != "FORTRAN 77") {
    return mlir::emitError(externalOp.getLoc())
           << "external functions with language '" << language
           << "' are not supported";
  }

  mlir::OpBuilder::InsertionGuard guard(builder);
  auto algorithmOp = builder.create<mlir::bmodelica::AlgorithmOp>(loc);
  builder.setInsertionPointToStart(
      builder.createBlock(&algorithmOp.getBodyRegion()));

  llvm::SmallVector<mlir::Value> args;
  llvm::SmallVector<mlir::Type> resultTypes;
  mlir::Value destination;

  // Arguments that may be modified by the external function, which are
  // passed by means of temporary memory.
  llvm::SmallVector<std::pair<mlir::Value, mlir::Value>> temporaries;

  if (externalOp.getBodyRegion().empty()) {
    // Default mapping of the external function: the inputs are the
    // arguments, and the only output is the result.
    llvm::SmallVector<mlir::modelica::VariableOp> outputs;

    for (auto variableOp :
         functionOp.getBody()->getOps<mlir::modelica::VariableOp>()) {
      auto causality = variableOp.getCausality();
      mlir::Type type = convertType(variableOp.getType(), variableOp.getLoc());

      if (!type) {
        return mlir::failure();
      }

      if (causality == mlir::modelica::Causality::input) {
        args.push_back(builder.create<mlir::bmodelica::VariableGetOp>(
            loc, type, variableOp.getSymName()));
      } else if (causality == mlir::modelica::Causality::output) {
        outputs.push_back(variableOp);
        resultTypes.push_back(type);
      }
    }

    if (outputs.size() > 1) {
      return mlir::emitError(externalOp.getLoc())
             << "external functions with multiple outputs require an "
                "explicit external call";
    }

    auto callOp = builder.create<mlir::bmodelica::ExternalCallOp>(
        loc, resultTypes, functionOp.getSymName(), args);

    callOp.setLanguage(language);

    if (!outputs.empty()) {
      builder.create<mlir::bmodelica::VariableSetOp>(
          loc, outputs[0].getSymNameAttr(), mlir::ValueRange(),
          callOp.getResult(0));
    }

    return mlir::success();
  }

  mlir::Block &body = externalOp.getBodyRegion().front();
  auto yieldOp = mlir::cast<mlir::modelica::YieldOp>(body.getTerminator());
  mlir::ValueRange yielded = yieldOp.getValues();

  if (externalOp.getHasOutput()) {
    destination = yielded.front();
    yielded = yielded.drop_front();

    mlir::Type type = convertType(destination.getType(), loc);

    if (!type) {
      return mlir::failure();
    }

    resultTypes.push_back(type);
  }

  // Arguments that are references to the outputs or protected variables of
  // the function can be modified by the external function.
  llvm::DenseSet<mlir::Operation *> skipped;

  if (destination) {
    if (auto refOp = destination.getDefiningOp<mlir::modelica::RefOp>();
        refOp && refOp->hasOneUse()) {
      skipped.insert(refOp);
    }
  }

  if (mlir::failed(convertExpressions(body, skipped))) {
    return mlir::failure();
  }

  for (mlir::Value arg : yielded) {
    mlir::Value value = lookup(arg);

    if (!value) {
      return mlir::failure();
    }

    auto refOp = arg.getDefiningOp<mlir::modelica::RefOp>();
    mlir::modelica::VariableOp variableOp =
        refOp && refOp.hasSimpleName() ? variables.lookup(refOp.getSimpleName())
                                       : nullptr;

    if (variableOp &&
        variableOp.getCausality() != mlir::modelica::Causality::input &&
        !mlir::isa<mlir::RankedTensorType>(value.getType())) {
      auto allocOp = builder.create<mlir::bmodelica::ArrayAllocOp>(
          loc, mlir::bmodelica::ArrayType::get({}, value.getType()),
          mlir::ValueRange());

      builder.create<mlir::bmodelica::StoreOp>(loc, value, allocOp);
      args.push_back(allocOp);
      temporaries.emplace_back(arg, allocOp);
      continue;
    }

    args.push_back(value);
  }

  auto callOp = builder.create<mlir::bmodelica::ExternalCallOp>(
      loc, resultTypes,
      externalOp.getFunction().value_or(functionOp.getSymName()), args);

  callOp.setLanguage(language);

  for (auto [arg, allocOp] : temporaries) {
    mlir::Value value = builder.create<mlir::bmodelica::LoadOp>(loc, allocOp);

    if (mlir::failed(assign(arg, value, loc))) {
      return mlir::failure();
    }
  }

  if (destination) {
    return assign(destination, callOp.getResult(0), loc);
  }

  return mlir::success();
}

//===---------------------------------------------------------------------===//
// Equations
//===---------------------------------------------------------------------===//

mlir::LogicalResult Converter::convertEquations(mlir::Block &block) {
  for (mlir::Operation &op : block) {
    if (auto forOp = mlir::dyn_cast<mlir::modelica::ForEquationOp>(op)) {
      if (mlir::failed(convertForEquation(forOp))) {
        return mlir::failure();
      }

      continue;
    }

    if (auto equationOp = mlir::dyn_cast<mlir::modelica::EquationOp>(op)) {
      if (mlir::failed(convertEquation(equationOp))) {
        return mlir::failure();
      }

      continue;
    }

    if (mlir::isa<mlir::modelica::IfEquationOp>(op)) {
      return mlir::emitError(op.getLoc())
             << "the if-equations must be replaced by "
                "equations before the conversion to Base "
                "Modelica";
    }

    if (mlir::isa<mlir::modelica::AssertOp>(op)) {
      mlir::emitWarning(op.getLoc())
          << "assertions within equations are not supported, and are ignored";

      continue;
    }

    if (mlir::isa<mlir::modelica::WhenEquationOp>(op)) {
      return mlir::emitError(op.getLoc())
             << "when-equations are not supported yet";
    }

    if (mlir::isa<mlir::modelica::ConnectOp>(op)) {
      return mlir::emitError(op.getLoc())
             << "the connections must be expanded before the "
                "conversion to Base Modelica";
    }

    return mlir::emitError(op.getLoc())
           << "'" << op.getName()
           << "' is not supported by the conversion to Base "
              "Modelica";
  }

  return mlir::success();
}

mlir::LogicalResult
Converter::convertForEquation(mlir::modelica::ForEquationOp op) {
  // The for-equations that are not over arithmetic progressions known at
  // compile time have been unrolled by the expansion of the equations.
  std::optional<Progression> progression;

  if (!op.hasImplicitRange()) {
    auto yieldOp = mlir::cast<mlir::modelica::YieldOp>(
        op.getRangeRegion().front().getTerminator());

    if (auto values = evaluator->evaluateVector(yieldOp.getValues()[0])) {
      progression = getProgression(*values);
    }
  }

  if (!progression) {
    return mlir::emitError(op.getLoc())
           << "the for-equations must be expanded before the "
              "conversion to Base Modelica";
  }

  // Base Modelica iterates with a positive step.
  if (progression->step < 0) {
    std::swap(progression->from, progression->to);
    progression->step = -progression->step;
  }

  auto forOp = builder.create<mlir::bmodelica::ForEquationOp>(
      op.getLoc(), progression->from, progression->to, progression->step);

  mlir::OpBuilder::InsertionGuard guard(builder);
  builder.setInsertionPointToStart(forOp.getBody());
  mapping.map(op.getInductionVariable(), forOp.getInduction());

  return convertEquations(op.getBodyRegion().front());
}

mlir::LogicalResult Converter::convertEquation(mlir::modelica::EquationOp op) {
  mlir::Location loc = op.getLoc();
  auto equationOp = builder.create<mlir::bmodelica::EquationOp>(loc);

  mlir::OpBuilder::InsertionGuard guard(builder);
  builder.setInsertionPointToStart(
      builder.createBlock(&equationOp.getBodyRegion()));

  mlir::Block &body = op.getBodyRegion().front();
  auto sidesOp =
      mlir::cast<mlir::modelica::EquationSidesOp>(body.getTerminator());

  // The sides are created by the Base Modelica equation.
  llvm::DenseSet<mlir::Operation *> skipped;
  skipped.insert(sidesOp.getLhs().getDefiningOp());
  skipped.insert(sidesOp.getRhs().getDefiningOp());

  if (mlir::failed(convertExpressions(body, skipped))) {
    return mlir::failure();
  }

  auto convertSide = [&](mlir::ValueRange values) -> mlir::Value {
    llvm::SmallVector<mlir::Value, 1> converted;

    for (mlir::Value value : values) {
      mlir::Value convertedValue = lookup(value);

      if (!convertedValue) {
        return nullptr;
      }

      converted.push_back(convertedValue);
    }

    return builder.create<mlir::bmodelica::EquationSideOp>(loc, converted);
  };

  mlir::Value lhs = convertSide(sidesOp.getLhsValues());

  if (!lhs) {
    return mlir::failure();
  }

  mlir::Value rhs = convertSide(sidesOp.getRhsValues());

  if (!rhs) {
    return mlir::failure();
  }

  builder.create<mlir::bmodelica::EquationSidesOp>(loc, lhs, rhs);
  return mlir::success();
}

//===---------------------------------------------------------------------===//
// Statements
//===---------------------------------------------------------------------===//

mlir::LogicalResult Converter::convertStatements(mlir::Block &block) {
  for (mlir::Operation &op : block) {
    if (mlir::failed(convertStatement(&op))) {
      return mlir::failure();
    }

    // The following statements are unreachable, and break and return
    // statements are terminators in Base Modelica.
    if (mlir::isa<mlir::modelica::BreakOp, mlir::modelica::ReturnOp>(op)) {
      break;
    }
  }

  return mlir::success();
}

mlir::LogicalResult Converter::convertLoopBody(mlir::Location loc,
                                               mlir::Block &block) {
  if (mlir::failed(convertStatements(block))) {
    return mlir::failure();
  }

  mlir::Block *body = builder.getInsertionBlock();

  if (body->empty() || !body->back().hasTrait<mlir::OpTrait::IsTerminator>()) {
    builder.create<mlir::bmodelica::YieldOp>(loc);
  }

  return mlir::success();
}

mlir::LogicalResult Converter::convertStatement(mlir::Operation *op) {
  mlir::Location loc = op->getLoc();

  if (auto assignmentOp = mlir::dyn_cast<mlir::modelica::AssignmentOp>(op)) {
    return convertAssignment(assignmentOp);
  }

  if (auto callOp = mlir::dyn_cast<mlir::modelica::CallStatementOp>(op)) {
    auto args = convertYieldedValues(callOp.getBodyRegion());

    if (mlir::failed(args)) {
      return mlir::failure();
    }

    auto orderedArgs =
        orderCallArguments(op, callOp.getCallee(), *args, callOp.getArgNames());

    if (mlir::failed(orderedArgs)) {
      return mlir::failure();
    }

    auto resultTypes = getFunctionResultTypes(callOp.getCallee(), loc);

    if (mlir::failed(resultTypes)) {
      return mlir::failure();
    }

    builder.create<mlir::bmodelica::CallOp>(loc, callOp.getCallee(),
                                            *resultTypes, *orderedArgs);

    return mlir::success();
  }

  if (auto ifOp = mlir::dyn_cast<mlir::modelica::IfOp>(op)) {
    auto condition = convertYieldedValues(ifOp.getConditionRegion());

    if (mlir::failed(condition)) {
      return mlir::failure();
    }

    bool hasElse = !ifOp.getElseRegion().empty();
    auto bmoIfOp =
        builder.create<mlir::bmodelica::IfOp>(loc, (*condition)[0], hasElse);

    mlir::OpBuilder::InsertionGuard guard(builder);
    builder.setInsertionPointToStart(bmoIfOp.thenBlock());

    if (mlir::failed(convertStatements(ifOp.getThenRegion().front()))) {
      return mlir::failure();
    }

    if (hasElse) {
      builder.setInsertionPointToStart(bmoIfOp.elseBlock());

      if (mlir::failed(convertStatements(ifOp.getElseRegion().front()))) {
        return mlir::failure();
      }
    }

    return mlir::success();
  }

  if (auto forOp = mlir::dyn_cast<mlir::modelica::ForOp>(op)) {
    return convertForStatement(forOp);
  }

  if (auto whileOp = mlir::dyn_cast<mlir::modelica::WhileOp>(op)) {
    auto bmoWhileOp = builder.create<mlir::bmodelica::WhileOp>(loc);
    mlir::OpBuilder::InsertionGuard guard(builder);

    builder.setInsertionPointToStart(
        builder.createBlock(&bmoWhileOp.getConditionRegion()));

    auto condition = convertYieldedValues(whileOp.getConditionRegion());

    if (mlir::failed(condition)) {
      return mlir::failure();
    }

    builder.create<mlir::bmodelica::ConditionOp>(loc, (*condition)[0]);

    builder.setInsertionPointToStart(
        builder.createBlock(&bmoWhileOp.getBodyRegion()));

    return convertLoopBody(loc, whileOp.getBodyRegion().front());
  }

  if (mlir::isa<mlir::modelica::BreakOp>(op)) {
    builder.create<mlir::bmodelica::BreakOp>(loc);
    return mlir::success();
  }

  if (mlir::isa<mlir::modelica::ReturnOp>(op)) {
    builder.create<mlir::bmodelica::ReturnOp>(loc);
    return mlir::success();
  }

  if (auto assertOp = mlir::dyn_cast<mlir::modelica::AssertOp>(op)) {
    return convertAssert(assertOp);
  }

  if (mlir::isa<mlir::modelica::WhenOp>(op)) {
    return mlir::emitError(op->getLoc())
           << "when-statements are not supported yet";
  }

  return mlir::emitError(op->getLoc())
         << "'" << op->getName()
         << "' is not supported by the conversion to Base "
            "Modelica";
}

/// Collect the operations computing the component reference of the
/// destination of an assignment, which are not to be converted as reads.
static void collectDestinationOps(mlir::Value destination,
                                  llvm::DenseSet<mlir::Operation *> &ops) {
  mlir::Value current = destination;

  while (mlir::Operation *op = current.getDefiningOp()) {
    if (!op->hasOneUse()) {
      return;
    }

    if (auto subscriptOp = mlir::dyn_cast<mlir::modelica::SubscriptOp>(op)) {
      ops.insert(op);
      current = subscriptOp.getArray();
      continue;
    }

    if (auto memberOp = mlir::dyn_cast<mlir::modelica::MemberOp>(op)) {
      ops.insert(op);
      current = memberOp.getObject();
      continue;
    }

    if (mlir::isa<mlir::modelica::RefOp>(op)) {
      ops.insert(op);
    }

    return;
  }
}

mlir::LogicalResult
Converter::convertAssignment(mlir::modelica::AssignmentOp op) {
  mlir::Block &body = op.getBodyRegion().front();
  auto sidesOp =
      mlir::cast<mlir::modelica::AssignmentSidesOp>(body.getTerminator());

  llvm::DenseSet<mlir::Operation *> skipped;

  for (mlir::Value destination : sidesOp.getDestinations()) {
    collectDestinationOps(destination, skipped);
  }

  if (mlir::failed(convertExpressions(body, skipped))) {
    return mlir::failure();
  }

  for (auto [destination, value] :
       llvm::zip_equal(sidesOp.getDestinations(), sidesOp.getValues())) {
    mlir::Value convertedValue = lookup(value);

    if (!convertedValue ||
        mlir::failed(assign(destination, convertedValue, op.getLoc()))) {
      return mlir::failure();
    }
  }

  return mlir::success();
}

mlir::LogicalResult Converter::assign(mlir::Value destination,
                                      mlir::Value value, mlir::Location loc) {
  llvm::SmallVector<mlir::modelica::SubscriptOp> subscriptOps;
  mlir::Value current = destination;

  while (auto subscriptOp =
             current.getDefiningOp<mlir::modelica::SubscriptOp>()) {
    subscriptOps.push_back(subscriptOp);
    current = subscriptOp.getArray();
  }

  // Elements of record variables.
  if (current.getDefiningOp<mlir::modelica::MemberOp>()) {
    return assignRecordElement(destination, value, loc);
  }

  auto refOp = current.getDefiningOp<mlir::modelica::RefOp>();

  if (!refOp || !refOp.hasSimpleName()) {
    return mlir::emitError(loc) << "only component references can be assigned";
  }

  mlir::modelica::VariableOp variableOp =
      variables.lookup(refOp.getSimpleName());

  if (!variableOp) {
    return mlir::emitError(loc) << "unknown variable " << refOp.getName();
  }

  mlir::Type variableType = convertType(variableOp.getType(), loc);

  if (!variableType) {
    return mlir::failure();
  }

  mlir::StringAttr name = variableOp.getSymNameAttr();

  if (subscriptOps.empty()) {
    if (!mlir::isa<mlir::RankedTensorType>(variableType)) {
      value = castTo(value, variableType, loc);
    }

    builder.create<mlir::bmodelica::VariableSetOp>(loc, name,
                                                   mlir::ValueRange(), value);
    return mlir::success();
  }

  if (subscriptOps.size() != 1) {
    return mlir::emitError(loc)
           << "assignments to multiple levels of subscripts are not supported";
  }

  mlir::modelica::SubscriptOp subscriptOp = subscriptOps.front();
  auto tensorType = mlir::cast<mlir::RankedTensorType>(variableType);
  llvm::SmallVector<mlir::Value> subscripts;
  bool allScalar = true;
  auto indices = subscriptOp.getIndices();
  size_t nextIndex = 0;

  for (bool isColon : subscriptOp.getColons()) {
    if (isColon) {
      allScalar = false;

      subscripts.push_back(builder.create<mlir::bmodelica::RangeUnboundedOp>(
          loc, mlir::bmodelica::RangeType::get(builder.getContext(),
                                               builder.getIndexType())));

      continue;
    }

    mlir::Value index = indices[nextIndex++];
    mlir::Value converted;

    if (mlir::isa<mlir::RankedTensorType>(index.getType())) {
      allScalar = false;
      converted = convertVectorIndex(index, loc);
    } else {
      converted = convertScalarIndex(index, loc);
    }

    if (!converted) {
      return mlir::failure();
    }

    subscripts.push_back(converted);
  }

  if (allScalar &&
      static_cast<int64_t>(subscripts.size()) == tensorType.getRank()) {
    builder.create<mlir::bmodelica::VariableSetOp>(
        loc, name, subscripts, castTo(value, tensorType.getElementType(), loc));

    return mlir::success();
  }

  mlir::Value tensor = builder.create<mlir::bmodelica::VariableGetOp>(
      loc, tensorType, name.getValue());

  mlir::Value updated = builder.create<mlir::bmodelica::TensorInsertSliceOp>(
      loc, tensorType, value, tensor, subscripts);

  builder.create<mlir::bmodelica::VariableSetOp>(loc, name, mlir::ValueRange(),
                                                 updated);
  return mlir::success();
}

mlir::LogicalResult Converter::assignRecordElement(mlir::Value destination,
                                                   mlir::Value value,
                                                   mlir::Location loc) {
  // The path from the variable to the element, with the subscripts of each
  // level.
  llvm::SmallVector<mlir::Attribute> path;
  llvm::SmallVector<llvm::SmallVector<mlir::Value>> levelSubscripts;
  mlir::Value current = destination;
  llvm::SmallVector<mlir::Value> pending;

  while (true) {
    if (auto subscriptOp =
            current.getDefiningOp<mlir::modelica::SubscriptOp>()) {
      if (llvm::is_contained(subscriptOp.getColons(), true)) {
        return mlir::emitError(loc)
               << "assignments to slices of record elements are not supported";
      }

      for (mlir::Value index : llvm::reverse(subscriptOp.getIndices())) {
        mlir::Value converted = convertScalarIndex(index, loc);

        if (!converted) {
          return mlir::failure();
        }

        pending.push_back(converted);
      }

      current = subscriptOp.getArray();
      continue;
    }

    llvm::StringRef name;

    if (auto memberOp = current.getDefiningOp<mlir::modelica::MemberOp>()) {
      name = memberOp.getMember();
      current = memberOp.getObject();
    } else if (auto refOp = current.getDefiningOp<mlir::modelica::RefOp>();
               refOp && refOp.hasSimpleName()) {
      name = refOp.getSimpleName();
      current = nullptr;
    } else {
      return mlir::emitError(loc)
             << "only component references can be assigned";
    }

    path.push_back(mlir::FlatSymbolRefAttr::get(builder.getContext(), name));
    levelSubscripts.emplace_back(pending.rbegin(), pending.rend());
    pending.clear();

    if (!current) {
      break;
    }
  }

  std::reverse(path.begin(), path.end());
  std::reverse(levelSubscripts.begin(), levelSubscripts.end());

  // The nested records are flattened into the record of the variable, whose
  // components are named after their dotted paths.
  std::string componentPath;

  for (size_t i = 1; i < path.size(); ++i) {
    if (i + 1 < path.size() && !levelSubscripts[i].empty()) {
      return mlir::emitError(loc) << "assignments to the elements of arrays "
                                     "of nested records are not supported";
    }

    componentPath +=
        (i == 1 ? "" : ".") +
        mlir::cast<mlir::FlatSymbolRefAttr>(path[i]).getValue().str();
  }

  llvm::SmallVector<mlir::Value> subscripts(levelSubscripts[0]);
  llvm::append_range(subscripts, levelSubscripts.back());

  llvm::SmallVector<int64_t> amounts = {
      static_cast<int64_t>(levelSubscripts[0].size()),
      static_cast<int64_t>(levelSubscripts.back().size())};

  auto setComponent = [&](llvm::StringRef component, mlir::Value element,
                          mlir::Type type) {
    if (!mlir::isa<mlir::RankedTensorType>(type)) {
      element = castTo(element, type, loc);
    }

    builder.create<mlir::bmodelica::VariableComponentSetOp>(
        loc,
        builder.getArrayAttr({path[0], mlir::FlatSymbolRefAttr::get(
                                           builder.getContext(), component)}),
        subscripts, builder.getI64ArrayAttr(amounts), element);
  };

  if (!mlir::isa<mlir::modelica::ObjectType>(
          mlir::getElementTypeOrSelf(destination.getType()))) {
    mlir::Type elementType = convertType(destination.getType(), loc);

    if (!elementType) {
      return mlir::failure();
    }

    setComponent(componentPath, value, elementType);
    return mlir::success();
  }

  // Nested records are assigned element by element.
  llvm::SmallVector<std::pair<std::string, mlir::Type>> leaves;
  getRecordLeaves(destination.getType(), leaves);

  for (const auto &[leafPath, leafType] : leaves) {
    mlir::Type converted = convertType(leafType, loc);

    if (!converted) {
      return mlir::failure();
    }

    mlir::Value element = builder.create<mlir::bmodelica::ComponentGetOp>(
        loc, converted, value, builder.getStringAttr(leafPath));

    setComponent(componentPath + "." + leafPath, element, converted);
  }

  return mlir::success();
}

mlir::LogicalResult Converter::convertForStatement(mlir::modelica::ForOp op) {
  mlir::Location loc = op.getLoc();
  mlir::Block &rangeBlock = op.getRangeRegion().front();
  mlir::Value range =
      mlir::cast<mlir::modelica::YieldOp>(rangeBlock.getTerminator())
          .getValues()[0];

  if (mlir::failed(convertExpressions(rangeBlock))) {
    return mlir::failure();
  }

  mlir::Value lowerBound;
  mlir::Value upperBound;
  mlir::Value step;
  mlir::Value vector;
  bool decreasing = false;

  // Integer ranges are iterated through their bounds, while the other ones,
  // as the Real ones, through their elements.
  auto rangeOp = range.getDefiningOp<mlir::modelica::RangeOp>();

  if (rangeOp && !mlir::isa<mlir::modelica::IntegerType>(
                     mlir::getElementTypeOrSelf(range.getType()))) {
    rangeOp = nullptr;
  }

  if (rangeOp) {
    // Iteration over the values of the range.
    lowerBound = lookup(rangeOp.getStart());
    upperBound = lookup(rangeOp.getStop());

    if (!lowerBound || !upperBound) {
      return mlir::failure();
    }

    if (mlir::Value rangeStep = rangeOp.getStep()) {
      step = lookup(rangeStep);

      if (!step) {
        return mlir::failure();
      }

      auto stepValue = mlir::dyn_cast_or_null<mlir::modelica::IntegerAttr>(
          evaluator->evaluate(rangeStep));

      if (!stepValue) {
        return mlir::emitError(op.getLoc())
               << "the step of the range of a for-statement must be known at "
                  "compile time";
      }

      if (stepValue.getValue() == 0) {
        return mlir::emitError(op.getLoc())
               << "the step of a range can't be zero";
      }

      decreasing = stepValue.getValue() < 0;
    } else {
      step = createIndex(loc, 1);
    }

    if (!mlir::isa<mlir::bmodelica::IntegerType, mlir::IndexType>(
            lowerBound.getType())) {
      return mlir::emitError(op.getLoc())
             << "for-statements are supported only on Integer ranges";
    }

    lowerBound = castTo(lowerBound, builder.getIndexType(), loc);
    upperBound = castTo(upperBound, builder.getIndexType(), loc);
    step = castTo(step, builder.getIndexType(), loc);
  } else {
    // Iteration over the elements of a vector.
    vector = lookup(range);

    if (!vector) {
      return mlir::failure();
    }

    lowerBound = createIndex(loc, 0);

    mlir::Value size = builder.create<mlir::bmodelica::SizeOp>(
        loc, mlir::bmodelica::IntegerType::get(builder.getContext()), vector,
        createIndex(loc, 0));

    upperBound = builder.create<mlir::bmodelica::SubOp>(
        loc, builder.getIndexType(), size, createIndex(loc, 1));

    step = createIndex(loc, 1);
  }

  mlir::Value inductionVar = builder.create<mlir::bmodelica::ArrayAllocaOp>(
      loc, mlir::bmodelica::ArrayType::get({}, builder.getIndexType()),
      mlir::ValueRange());

  builder.create<mlir::bmodelica::StoreOp>(loc, lowerBound, inductionVar);

  auto forOp = builder.create<mlir::bmodelica::ForOp>(loc, mlir::ValueRange());
  mlir::OpBuilder::InsertionGuard guard(builder);

  mlir::Block *conditionBlock =
      builder.createBlock(&forOp.getConditionRegion());
  mlir::Block *bodyBlock = builder.createBlock(&forOp.getBodyRegion());
  mlir::Block *stepBlock = builder.createBlock(&forOp.getStepRegion());

  // Condition.
  builder.setInsertionPointToStart(conditionBlock);
  mlir::Value inductionValue =
      builder.create<mlir::bmodelica::LoadOp>(loc, inductionVar);
  mlir::Type boolType = mlir::bmodelica::BooleanType::get(builder.getContext());
  mlir::Value condition;

  if (decreasing) {
    condition = builder.create<mlir::bmodelica::GteOp>(
        loc, boolType, inductionValue, upperBound);
  } else {
    condition = builder.create<mlir::bmodelica::LteOp>(
        loc, boolType, inductionValue, upperBound);
  }

  builder.create<mlir::bmodelica::ConditionOp>(loc, condition);

  // Body.
  builder.setInsertionPointToStart(bodyBlock);
  inductionValue = builder.create<mlir::bmodelica::LoadOp>(loc, inductionVar);

  if (vector) {
    mapping.map(op.getInductionVariable(),
                builder
                    .create<mlir::bmodelica::TensorExtractOp>(loc, vector,
                                                              inductionValue)
                    .getResult());
  } else {
    mapping.map(op.getInductionVariable(), inductionValue);
  }

  if (mlir::failed(convertLoopBody(loc, op.getBodyRegion().front()))) {
    return mlir::failure();
  }

  // Step.
  builder.setInsertionPointToStart(stepBlock);
  inductionValue = builder.create<mlir::bmodelica::LoadOp>(loc, inductionVar);

  mlir::Value incremented = builder.create<mlir::bmodelica::AddOp>(
      loc, builder.getIndexType(), inductionValue, step);

  builder.create<mlir::bmodelica::StoreOp>(loc, incremented, inductionVar);
  builder.create<mlir::bmodelica::YieldOp>(loc);

  return mlir::success();
}

mlir::LogicalResult Converter::convertAssert(mlir::modelica::AssertOp op) {
  mlir::Location loc = op.getLoc();
  mlir::Block &body = op.getBodyRegion().front();
  auto yieldOp = mlir::cast<mlir::modelica::YieldOp>(body.getTerminator());
  mlir::ValueRange values = yieldOp.getValues();

  // The message and the level are attributes of the Base Modelica operation,
  // and thus must be known at compile time.
  std::string message = "Assertion failed";

  if (auto messageAttr =
          mlir::dyn_cast_or_null<mlir::modelica::StringValueAttr>(
              evaluator->evaluate(values[1]))) {
    message = messageAttr.getValue().str();
  }

  // AssertionLevel = enumeration(error, warning).
  auto level = mlir::bmodelica::AssertionLevel::Error;

  if (values.size() > 2) {
    if (auto levelAttr =
            mlir::dyn_cast_or_null<mlir::modelica::EnumLiteralAttr>(
                evaluator->evaluate(values[2]));
        levelAttr && levelAttr.getLiteral() == "warning") {
      level = mlir::bmodelica::AssertionLevel::Warning;
    }
  }

  // Skip the operations computing only the message and the level.
  llvm::DenseSet<mlir::Operation *> conditionOps;
  llvm::SmallVector<mlir::Value> worklist = {values[0]};

  while (!worklist.empty()) {
    mlir::Operation *definingOp = worklist.pop_back_val().getDefiningOp();

    if (definingOp && conditionOps.insert(definingOp).second) {
      llvm::append_range(worklist, definingOp->getOperands());

      definingOp->walk([&](mlir::Operation *nestedOp) {
        for (mlir::Value operand : nestedOp->getOperands()) {
          if (operand.getParentBlock() == &body) {
            worklist.push_back(operand);
          }
        }
      });
    }
  }

  llvm::DenseSet<mlir::Operation *> skipped;

  for (mlir::Operation &nestedOp : body) {
    if (!conditionOps.contains(&nestedOp)) {
      skipped.insert(&nestedOp);
    }
  }

  auto bmoAssertOp = builder.create<mlir::bmodelica::AssertOp>(
      loc, builder.getStringAttr(message), level);

  mlir::OpBuilder::InsertionGuard guard(builder);
  builder.setInsertionPointToStart(
      builder.createBlock(&bmoAssertOp.getConditionRegion()));

  if (mlir::failed(convertExpressions(body, skipped))) {
    return mlir::failure();
  }

  mlir::Value condition = lookup(values[0]);

  if (!condition) {
    return mlir::failure();
  }

  builder.create<mlir::bmodelica::YieldOp>(loc, condition);
  return mlir::success();
}

//===---------------------------------------------------------------------===//
// Expressions
//===---------------------------------------------------------------------===//

mlir::LogicalResult Converter::convertExpressions(
    mlir::Block &block, const llvm::DenseSet<mlir::Operation *> &skipped) {
  for (mlir::Operation &op : block) {
    if (op.hasTrait<mlir::OpTrait::IsTerminator>() || skipped.contains(&op)) {
      continue;
    }

    if (mlir::failed(convertExpression(&op))) {
      return mlir::failure();
    }
  }

  return mlir::success();
}

template <typename Op>
mlir::LogicalResult Converter::convertOneToOne(mlir::Operation *op) {
  llvm::SmallVector<mlir::Type, 1> resultTypes;
  llvm::SmallVector<mlir::Value> operands;

  for (mlir::Type type : op->getResultTypes()) {
    mlir::Type converted = convertType(type, op->getLoc());

    if (!converted) {
      return mlir::failure();
    }

    resultTypes.push_back(converted);
  }

  for (mlir::Value operand : op->getOperands()) {
    mlir::Value converted = lookup(operand);

    if (!converted) {
      return mlir::failure();
    }

    operands.push_back(converted);
  }

  auto newOp = builder.create<Op>(op->getLoc(), mlir::TypeRange(resultTypes),
                                  mlir::ValueRange(operands));

  for (auto [oldResult, newResult] :
       llvm::zip_equal(op->getResults(), newOp->getResults())) {
    mapping.map(oldResult, newResult);
  }

  return mlir::success();
}

mlir::LogicalResult Converter::convertExpression(mlir::Operation *op) {
  mlir::Location loc = op->getLoc();

  auto passThrough = [&](mlir::Value operand) -> mlir::LogicalResult {
    mlir::Value converted = lookup(operand);

    if (!converted) {
      return mlir::failure();
    }

    mapping.map(op->getResult(0), converted);
    return mlir::success();
  };

  if (auto constantOp = mlir::dyn_cast<mlir::modelica::ConstantOp>(op)) {
    mlir::TypedAttr attr = convertAttribute(constantOp.getValue(), loc);

    if (!attr) {
      return mlir::failure();
    }

    mapping.map(
        constantOp.getResult(),
        builder.create<mlir::bmodelica::ConstantOp>(loc, attr).getResult());

    return mlir::success();
  }

  if (auto refOp = mlir::dyn_cast<mlir::modelica::RefOp>(op)) {
    if (!refOp.hasSimpleName() || !variables.contains(refOp.getSimpleName())) {
      return mlir::emitError(refOp.getLoc())
             << "unknown variable " << refOp.getName();
    }

    mlir::Type type = convertType(refOp.getResult().getType(), loc);

    if (!type) {
      return mlir::failure();
    }

    mapping.map(refOp.getResult(), builder
                                       .create<mlir::bmodelica::VariableGetOp>(
                                           loc, type, refOp.getSimpleName())
                                       .getResult());

    return mlir::success();
  }

  // Elements of record values.
  if (auto memberOp = mlir::dyn_cast<mlir::modelica::MemberOp>(op)) {
    llvm::StringRef member = memberOp.getMember();
    mlir::Type resultType = memberOp.getResult().getType();
    bool isRecord = mlir::isa<mlir::modelica::ObjectType>(
        mlir::getElementTypeOrSelf(resultType));

    // Member of a nested record.
    if (auto it = nestedRecords.find(memberOp.getObject());
        it != nestedRecords.end()) {
      NestedRecord nested = it->second;

      if (isRecord) {
        nested.path += "." + member.str();
        nestedRecords[memberOp.getResult()] = nested;
        return mlir::success();
      }

      mlir::Value element = getNestedElement(nested, member, resultType, loc);

      if (!element) {
        return mlir::failure();
      }

      mapping.map(memberOp.getResult(), element);
      return mlir::success();
    }

    mlir::Value record = lookup(memberOp.getObject());

    if (!record) {
      return mlir::failure();
    }

    // Nested records are created only when used as values.
    if (isRecord) {
      nestedRecords[memberOp.getResult()] = {record, member.str(), {}, {}};
      return mlir::success();
    }

    mlir::Type type = convertType(resultType, loc);

    if (!type) {
      return mlir::failure();
    }

    mapping.map(memberOp.getResult(),
                builder
                    .create<mlir::bmodelica::ComponentGetOp>(
                        loc, type, record, builder.getStringAttr(member))
                    .getResult());

    return mlir::success();
  }

  // The ranges are converted depending on their usage.
  if (mlir::isa<mlir::modelica::RangeOp>(op)) {
    return mlir::success();
  }

  if (mlir::isa<mlir::modelica::TimeOp>(op)) {
    mapping.map(op->getResult(0),
                builder.create<mlir::bmodelica::TimeOp>(loc).getResult());
    return mlir::success();
  }

  if (auto subscriptOp = mlir::dyn_cast<mlir::modelica::SubscriptOp>(op)) {
    return convertSubscript(subscriptOp);
  }

  if (auto ifExprOp = mlir::dyn_cast<mlir::modelica::IfExprOp>(op)) {
    return convertIfExpr(ifExprOp);
  }

  if (auto arrayOp = mlir::dyn_cast<mlir::modelica::ArrayOp>(op)) {
    return convertArray(arrayOp);
  }

  if (auto arrayForOp = mlir::dyn_cast<mlir::modelica::ArrayForOp>(op)) {
    return convertArrayFor(arrayForOp);
  }

  if (auto reductionOp = mlir::dyn_cast<mlir::modelica::ReductionOp>(op)) {
    return convertReduction(reductionOp);
  }

  if (auto callOp = mlir::dyn_cast<mlir::modelica::CallOp>(op)) {
    return convertCall(callOp);
  }

  if (mlir::isa<mlir::modelica::FillOp, mlir::modelica::ZerosOp,
                mlir::modelica::OnesOp>(op)) {
    auto resultType = mlir::dyn_cast_or_null<mlir::RankedTensorType>(
        convertType(op->getResult(0).getType(), loc));

    if (!resultType) {
      return mlir::failure();
    }

    mlir::Type elementType = resultType.getElementType();
    mlir::ValueRange sizes = op->getOperands();
    mlir::Value value;

    if (auto fillOp = mlir::dyn_cast<mlir::modelica::FillOp>(op)) {
      value = lookup(fillOp.getValue());
      sizes = fillOp.getSizes();

      if (!value) {
        return mlir::failure();
      }

      if (mlir::isa<mlir::RankedTensorType>(value.getType())) {
        return mlir::emitError(op->getLoc())
               << "fill of arrays is not supported";
      }

      value = castTo(value, elementType, loc);
    } else {
      int64_t constant = mlir::isa<mlir::modelica::OnesOp>(op) ? 1 : 0;

      value = builder.create<mlir::bmodelica::ConstantOp>(
          loc,
          mlir::bmodelica::IntegerAttr::get(builder.getContext(), constant));

      value = castTo(value, elementType, loc);
    }

    // The dimensions known at compile time become static.
    llvm::SmallVector<int64_t> shape(resultType.getShape());
    llvm::SmallVector<mlir::Value> dynamicSizes;

    for (auto [size, dimension] : llvm::zip_equal(sizes, shape)) {
      if (dimension == mlir::ShapedType::kDynamic) {
        if (auto sizeAttr = mlir::dyn_cast_or_null<mlir::modelica::IntegerAttr>(
                evaluator->evaluate(size))) {
          dimension = sizeAttr.getValue();
          continue;
        }

        mlir::Value converted = lookup(size);

        if (!converted) {
          return mlir::failure();
        }

        dynamicSizes.push_back(castTo(converted, builder.getIndexType(), loc));
      }
    }

    mapping.map(op->getResult(0),
                builder
                    .create<mlir::bmodelica::TensorBroadcastOp>(
                        loc, resultType.clone(shape), value, dynamicSizes)
                    .getResult());

    return mlir::success();
  }

  if (auto reduceOp = mlir::dyn_cast<mlir::modelica::ArrayReduceOp>(op)) {
    switch (reduceOp.getKind()) {
    case mlir::modelica::ReductionKind::sum:
      return convertOneToOne<mlir::bmodelica::SumOp>(op);
    case mlir::modelica::ReductionKind::product:
      return convertOneToOne<mlir::bmodelica::ProductOp>(op);
    case mlir::modelica::ReductionKind::min:
      return convertOneToOne<mlir::bmodelica::MinOp>(op);
    case mlir::modelica::ReductionKind::max:
      return convertOneToOne<mlir::bmodelica::MaxOp>(op);
    }
  }

  if (auto sizeOp = mlir::dyn_cast<mlir::modelica::SizeOp>(op)) {
    mlir::Type resultType = convertType(sizeOp.getResult().getType(), loc);
    auto nestedIt = nestedRecords.find(sizeOp.getArray());
    mlir::Value array;

    if (nestedIt == nestedRecords.end()) {
      array = lookup(sizeOp.getArray());
    }

    if ((!array && nestedIt == nestedRecords.end()) || !resultType) {
      return mlir::failure();
    }

    // The dimensions of arrays of records are the leading ones of the arrays
    // of their elements.
    if (mlir::isa<mlir::modelica::ObjectType>(
            mlir::getElementTypeOrSelf(sizeOp.getArray().getType()))) {
      llvm::SmallVector<std::pair<std::string, mlir::Type>> leaves;
      getRecordLeaves(sizeOp.getArray().getType(), leaves, "",
                      mlir::modelica::getShape(sizeOp.getArray().getType()));

      if (leaves.empty() ||
          (!sizeOp.getDim() &&
           mlir::modelica::getShape(leaves.front().second).size() !=
               mlir::modelica::getShape(sizeOp.getArray().getType()).size())) {
        return mlir::emitError(sizeOp.getLoc())
               << "the sizes of arrays of records with array elements can "
                  "only be computed one dimension at a time";
      }

      if (nestedIt != nestedRecords.end()) {
        // The leaf of a nested record, without the dimensions of the arrays
        // of records.
        llvm::SmallVector<std::pair<std::string, mlir::Type>> elementLeaves;
        getRecordLeaves(sizeOp.getArray().getType(), elementLeaves);

        array = getNestedElement(nestedIt->second, elementLeaves.front().first,
                                 leaves.front().second, loc);
      } else {
        mlir::Type leafType = convertType(leaves.front().second, loc);

        if (!leafType) {
          return mlir::failure();
        }

        array = builder.create<mlir::bmodelica::ComponentGetOp>(
            loc, leafType, array, builder.getStringAttr(leaves.front().first));
      }

      if (!array) {
        return mlir::failure();
      }
    }

    mlir::Value result;

    if (mlir::Value dimension = sizeOp.getDim()) {
      mlir::Value index = convertScalarIndex(dimension, loc);

      if (!index) {
        return mlir::failure();
      }

      result = builder.create<mlir::bmodelica::SizeOp>(loc, resultType, array,
                                                       index);
    } else {
      result = builder.create<mlir::bmodelica::SizeOp>(loc, resultType, array,
                                                       mlir::Value());
    }

    mapping.map(sizeOp.getResult(), result);
    return mlir::success();
  }

  if (auto promoteOp = mlir::dyn_cast<mlir::modelica::PromoteOp>(op)) {
    // Appending dimensions of size 1 doesn't change the order of the
    // elements.
    mlir::Value operand = lookup(promoteOp.getOperand());
    auto resultType = mlir::dyn_cast_or_null<mlir::RankedTensorType>(
        convertType(promoteOp.getResult().getType(), loc));

    if (!operand || !resultType) {
      return mlir::failure();
    }

    if (!resultType.hasStaticShape()) {
      return mlir::emitError(op->getLoc())
             << "promote of arrays with dimensions not known "
                "at compile time is not supported";
    }

    llvm::SmallVector<mlir::Value> elements;

    if (mlir::failed(
            getElements(operand, resultType.getElementType(), loc, elements))) {
      return mlir::failure();
    }

    mapping.map(promoteOp.getResult(),
                builder
                    .create<mlir::bmodelica::TensorFromElementsOp>(
                        loc, resultType, elements)
                    .getResult());

    return mlir::success();
  }

  if (auto semiLinearOp = mlir::dyn_cast<mlir::modelica::SemiLinearOp>(op)) {
    // semiLinear(x, kPos, kNeg) = if x >= 0 then kPos * x else kNeg * x.
    mlir::Type resultType =
        convertType(semiLinearOp.getResult().getType(), loc);

    if (!resultType) {
      return mlir::failure();
    }

    if (mlir::isa<mlir::RankedTensorType>(resultType)) {
      return mlir::emitError(op->getLoc())
             << "semiLinear of arrays is not supported";
    }

    llvm::SmallVector<mlir::Value, 3> operands;

    for (mlir::Value operand : semiLinearOp.getValues()) {
      mlir::Value converted = lookup(operand);

      if (!converted) {
        return mlir::failure();
      }

      operands.push_back(converted);
    }

    mlir::Value zero = builder.create<mlir::bmodelica::ConstantOp>(
        loc, mlir::bmodelica::IntegerAttr::get(builder.getContext(), 0));

    mlir::Value condition = builder.create<mlir::bmodelica::GteOp>(
        loc, mlir::bmodelica::BooleanType::get(builder.getContext()),
        operands[0], zero);

    mlir::Value positive = builder.create<mlir::bmodelica::MulOp>(
        loc, resultType, operands[1], operands[0]);

    mlir::Value negative = builder.create<mlir::bmodelica::MulOp>(
        loc, resultType, operands[2], operands[0]);

    mapping.map(semiLinearOp.getResult(),
                builder
                    .create<mlir::bmodelica::SelectOp>(
                        loc, resultType, condition, positive, negative)
                    .getResult(0));

    return mlir::success();
  }

  if (auto scalarOp = mlir::dyn_cast<mlir::modelica::ScalarOp>(op)) {
    mlir::Value array = lookup(scalarOp.getOperand());

    if (!array) {
      return mlir::failure();
    }

    auto tensorType = mlir::cast<mlir::RankedTensorType>(array.getType());

    llvm::SmallVector<mlir::Value> indices(tensorType.getRank(),
                                           createIndex(loc, 0));

    mapping.map(
        scalarOp.getResult(),
        builder.create<mlir::bmodelica::TensorExtractOp>(loc, array, indices)
            .getResult());

    return mlir::success();
  }

  // Operations without a counterpart in Base Modelica, whose result is the
  // value of one of their operands.
  if (mlir::isa<mlir::modelica::EnumToIntegerOp,
                mlir::modelica::IntegerToEnumOp, mlir::modelica::NoEventOp>(
          op)) {
    return passThrough(op->getOperand(0));
  }

  if (auto smoothOp = mlir::dyn_cast<mlir::modelica::SmoothOp>(op)) {
    return passThrough(smoothOp.getExpr());
  }

  if (auto homotopyOp = mlir::dyn_cast<mlir::modelica::HomotopyOp>(op)) {
    return passThrough(homotopyOp.getActual());
  }

  return llvm::TypeSwitch<mlir::Operation *, mlir::LogicalResult>(op)
      .Case<mlir::modelica::NegateOp>(
          [&](auto) { return convertOneToOne<mlir::bmodelica::NegateOp>(op); })
      .Case<mlir::modelica::AddOp>(
          [&](auto) { return convertOneToOne<mlir::bmodelica::AddOp>(op); })
      .Case<mlir::modelica::SubOp>(
          [&](auto) { return convertOneToOne<mlir::bmodelica::SubOp>(op); })
      .Case<mlir::modelica::MulOp>(
          [&](auto) { return convertOneToOne<mlir::bmodelica::MulOp>(op); })
      .Case<mlir::modelica::DivOp>(
          [&](auto) { return convertOneToOne<mlir::bmodelica::DivOp>(op); })
      .Case<mlir::modelica::PowOp>(
          [&](auto) { return convertOneToOne<mlir::bmodelica::PowOp>(op); })
      .Case<mlir::modelica::AddEWOp>(
          [&](auto) { return convertOneToOne<mlir::bmodelica::AddEWOp>(op); })
      .Case<mlir::modelica::SubEWOp>(
          [&](auto) { return convertOneToOne<mlir::bmodelica::SubEWOp>(op); })
      .Case<mlir::modelica::MulEWOp>(
          [&](auto) { return convertOneToOne<mlir::bmodelica::MulEWOp>(op); })
      .Case<mlir::modelica::DivEWOp>(
          [&](auto) { return convertOneToOne<mlir::bmodelica::DivEWOp>(op); })
      .Case<mlir::modelica::PowEWOp>(
          [&](auto) { return convertOneToOne<mlir::bmodelica::PowEWOp>(op); })
      .Case<mlir::modelica::EqOp>(
          [&](auto) { return convertOneToOne<mlir::bmodelica::EqOp>(op); })
      .Case<mlir::modelica::NotEqOp>(
          [&](auto) { return convertOneToOne<mlir::bmodelica::NotEqOp>(op); })
      .Case<mlir::modelica::LtOp>(
          [&](auto) { return convertOneToOne<mlir::bmodelica::LtOp>(op); })
      .Case<mlir::modelica::LteOp>(
          [&](auto) { return convertOneToOne<mlir::bmodelica::LteOp>(op); })
      .Case<mlir::modelica::GtOp>(
          [&](auto) { return convertOneToOne<mlir::bmodelica::GtOp>(op); })
      .Case<mlir::modelica::GteOp>(
          [&](auto) { return convertOneToOne<mlir::bmodelica::GteOp>(op); })
      .Case<mlir::modelica::NotOp>(
          [&](auto) { return convertOneToOne<mlir::bmodelica::NotOp>(op); })
      .Case<mlir::modelica::AndOp>(
          [&](auto) { return convertOneToOne<mlir::bmodelica::AndOp>(op); })
      .Case<mlir::modelica::OrOp>(
          [&](auto) { return convertOneToOne<mlir::bmodelica::OrOp>(op); })
      .Case<mlir::modelica::AbsOp>(
          [&](auto) { return convertOneToOne<mlir::bmodelica::AbsOp>(op); })
      .Case<mlir::modelica::SignOp>(
          [&](auto) { return convertOneToOne<mlir::bmodelica::SignOp>(op); })
      .Case<mlir::modelica::SqrtOp>(
          [&](auto) { return convertOneToOne<mlir::bmodelica::SqrtOp>(op); })
      .Case<mlir::modelica::CeilOp>(
          [&](auto) { return convertOneToOne<mlir::bmodelica::CeilOp>(op); })
      .Case<mlir::modelica::FloorOp>(
          [&](auto) { return convertOneToOne<mlir::bmodelica::FloorOp>(op); })
      .Case<mlir::modelica::IntegerOp>(
          [&](auto) { return convertOneToOne<mlir::bmodelica::IntegerOp>(op); })
      .Case<mlir::modelica::DivTruncOp>([&](auto) {
        return convertOneToOne<mlir::bmodelica::DivTruncOp>(op);
      })
      .Case<mlir::modelica::ModOp>(
          [&](auto) { return convertOneToOne<mlir::bmodelica::ModOp>(op); })
      .Case<mlir::modelica::RemOp>(
          [&](auto) { return convertOneToOne<mlir::bmodelica::RemOp>(op); })
      .Case<mlir::modelica::MinOp>(
          [&](auto) { return convertOneToOne<mlir::bmodelica::MinOp>(op); })
      .Case<mlir::modelica::MaxOp>(
          [&](auto) { return convertOneToOne<mlir::bmodelica::MaxOp>(op); })
      .Case<mlir::modelica::SinOp>(
          [&](auto) { return convertOneToOne<mlir::bmodelica::SinOp>(op); })
      .Case<mlir::modelica::CosOp>(
          [&](auto) { return convertOneToOne<mlir::bmodelica::CosOp>(op); })
      .Case<mlir::modelica::TanOp>(
          [&](auto) { return convertOneToOne<mlir::bmodelica::TanOp>(op); })
      .Case<mlir::modelica::AsinOp>(
          [&](auto) { return convertOneToOne<mlir::bmodelica::AsinOp>(op); })
      .Case<mlir::modelica::AcosOp>(
          [&](auto) { return convertOneToOne<mlir::bmodelica::AcosOp>(op); })
      .Case<mlir::modelica::AtanOp>(
          [&](auto) { return convertOneToOne<mlir::bmodelica::AtanOp>(op); })
      .Case<mlir::modelica::Atan2Op>(
          [&](auto) { return convertOneToOne<mlir::bmodelica::Atan2Op>(op); })
      .Case<mlir::modelica::SinhOp>(
          [&](auto) { return convertOneToOne<mlir::bmodelica::SinhOp>(op); })
      .Case<mlir::modelica::CoshOp>(
          [&](auto) { return convertOneToOne<mlir::bmodelica::CoshOp>(op); })
      .Case<mlir::modelica::TanhOp>(
          [&](auto) { return convertOneToOne<mlir::bmodelica::TanhOp>(op); })
      .Case<mlir::modelica::ExpOp>(
          [&](auto) { return convertOneToOne<mlir::bmodelica::ExpOp>(op); })
      .Case<mlir::modelica::LogOp>(
          [&](auto) { return convertOneToOne<mlir::bmodelica::LogOp>(op); })
      .Case<mlir::modelica::Log10Op>(
          [&](auto) { return convertOneToOne<mlir::bmodelica::Log10Op>(op); })
      .Case<mlir::modelica::TransposeOp>([&](auto) {
        return convertOneToOne<mlir::bmodelica::TransposeOp>(op);
      })
      .Case<mlir::modelica::SymmetricOp>([&](auto) {
        return convertOneToOne<mlir::bmodelica::SymmetricOp>(op);
      })
      .Case<mlir::modelica::IdentityOp>([&](auto) {
        return convertOneToOne<mlir::bmodelica::IdentityOp>(op);
      })
      .Case<mlir::modelica::DiagonalOp>([&](auto) {
        return convertOneToOne<mlir::bmodelica::DiagonalOp>(op);
      })
      .Case<mlir::modelica::LinspaceOp>([&](auto) {
        return convertOneToOne<mlir::bmodelica::LinspaceOp>(op);
      })
      .Case<mlir::modelica::NDimsOp>(
          [&](auto) { return convertOneToOne<mlir::bmodelica::NDimsOp>(op); })
      .Case<mlir::modelica::DerOp>(
          [&](auto) { return convertOneToOne<mlir::bmodelica::DerOp>(op); })
      .Default([&](mlir::Operation *) {
        return mlir::emitError(op->getLoc())
               << "'" << op->getName()
               << "' is not supported by the conversion to "
                  "Base Modelica";
      });
}

mlir::Value Converter::lookup(mlir::Value value) {
  mlir::Location loc = value.getLoc();

  if (mlir::Attribute iteratorValue = evaluator->getValue(value)) {
    mlir::TypedAttr attr = convertAttribute(iteratorValue, loc);

    if (!attr) {
      return nullptr;
    }

    return builder.create<mlir::bmodelica::ConstantOp>(loc, attr);
  }

  if (mlir::Value converted = mapping.lookupOrNull(value)) {
    return converted;
  }

  if (auto it = nestedRecords.find(value); it != nestedRecords.end()) {
    mlir::Value record = createNestedRecord(value.getType(), it->second, loc);

    if (record) {
      mapping.map(value, record);
    }

    return record;
  }

  if (value.getDefiningOp<mlir::modelica::RangeOp>()) {
    // Ranges used as arrays.
    mlir::Attribute attr = evaluator->evaluate(value);

    if (!attr) {
      mlir::emitError(loc) << "ranges used as arrays must have bounds known at "
                              "compile time";

      return nullptr;
    }

    mlir::TypedAttr converted = convertAttribute(attr, loc);

    if (!converted) {
      return nullptr;
    }

    return builder.create<mlir::bmodelica::ConstantOp>(loc, converted);
  }

  mlir::emitError(loc) << "value not converted";
  return nullptr;
}

mlir::FailureOr<llvm::SmallVector<mlir::Value>>
Converter::convertYieldedValues(mlir::Region &region) {
  mlir::Block &block = region.front();

  if (mlir::failed(convertExpressions(block))) {
    return mlir::failure();
  }

  llvm::SmallVector<mlir::Value> result;

  for (mlir::Value value : block.getTerminator()->getOperands()) {
    mlir::Value converted = lookup(value);

    if (!converted) {
      return mlir::failure();
    }

    result.push_back(converted);
  }

  return result;
}

mlir::Value Converter::createIndex(mlir::Location loc, int64_t value) {
  return builder.create<mlir::bmodelica::ConstantOp>(
      loc, builder.getIndexAttr(value));
}

mlir::Value Converter::castTo(mlir::Value value, mlir::Type type,
                              mlir::Location loc) {
  if (value.getType() == type || mlir::isa<mlir::TensorType>(type) ||
      mlir::isa<mlir::TensorType>(value.getType())) {
    return value;
  }

  return builder.create<mlir::bmodelica::CastOp>(loc, type, value);
}

mlir::Value Converter::convertScalarIndex(mlir::Value index,
                                          mlir::Location loc) {
  if (mlir::Attribute iteratorValue = evaluator->getValue(index)) {
    if (auto intAttr =
            mlir::dyn_cast<mlir::modelica::IntegerAttr>(iteratorValue)) {
      return createIndex(loc, intAttr.getValue());
    }

    // Enumeration literals select their position within the enumeration.
    if (auto enumAttr =
            mlir::dyn_cast<mlir::modelica::EnumLiteralAttr>(iteratorValue)) {
      return createIndex(loc, enumAttr.getOrdinal() - 1);
    }
  }

  mlir::Type indexType = builder.getIndexType();

  // Integer arithmetic is recreated on values of type 'index', so that the
  // accesses depending on induction variables are kept affine.
  if (mlir::isa<mlir::modelica::IntegerType>(index.getType())) {
    if (auto constantOp = index.getDefiningOp<mlir::modelica::ConstantOp>()) {
      if (auto intAttr = mlir::dyn_cast<mlir::modelica::IntegerAttr>(
              constantOp.getValue())) {
        return createIndex(loc, intAttr.getValue());
      }
    }
  }

  // Enumeration literals select their position within the enumeration.
  if (auto constantOp = index.getDefiningOp<mlir::modelica::ConstantOp>()) {
    if (auto enumAttr = mlir::dyn_cast<mlir::modelica::EnumLiteralAttr>(
            constantOp.getValue())) {
      return createIndex(loc, enumAttr.getOrdinal() - 1);
    }
  }

  if (mlir::isa<mlir::modelica::IntegerType>(index.getType())) {

    mlir::Operation *op = index.getDefiningOp();

    if (op &&
        mlir::isa<mlir::modelica::AddOp, mlir::modelica::SubOp,
                  mlir::modelica::MulOp, mlir::modelica::NegateOp>(op) &&
        llvm::all_of(op->getOperandTypes(), [](mlir::Type type) {
          return mlir::isa<mlir::modelica::IntegerType>(type);
        })) {
      llvm::SmallVector<mlir::Value, 2> operands;

      for (mlir::Value operand : op->getOperands()) {
        mlir::Value converted = convertScalarIndex(operand, loc);

        if (!converted) {
          return nullptr;
        }

        operands.push_back(converted);
      }

      if (mlir::isa<mlir::modelica::AddOp>(op)) {
        return builder.createOrFold<mlir::bmodelica::AddOp>(
            loc, indexType, operands[0], operands[1]);
      }

      if (mlir::isa<mlir::modelica::SubOp>(op)) {
        return builder.createOrFold<mlir::bmodelica::SubOp>(
            loc, indexType, operands[0], operands[1]);
      }

      if (mlir::isa<mlir::modelica::MulOp>(op)) {
        return builder.createOrFold<mlir::bmodelica::MulOp>(
            loc, indexType, operands[0], operands[1]);
      }

      return builder.createOrFold<mlir::bmodelica::NegateOp>(loc, indexType,
                                                             operands[0]);
    }
  }

  mlir::Value converted = lookup(index);

  if (!converted) {
    return nullptr;
  }

  // Boolean dimensions are indexed by false and true.
  converted = castTo(converted, indexType, loc);

  // Enumeration values are represented by their ordinals, starting from one.
  if (mlir::isa<mlir::modelica::EnumerationType>(index.getType())) {
    converted = builder.createOrFold<mlir::bmodelica::SubOp>(
        loc, indexType, converted, createIndex(loc, 1));
  }

  return converted;
}

mlir::Value Converter::convertVectorIndex(mlir::Value index,
                                          mlir::Location loc) {
  auto rangeType = mlir::bmodelica::RangeType::get(builder.getContext(),
                                                   builder.getIndexType());

  if (auto rangeOp = index.getDefiningOp<mlir::modelica::RangeOp>()) {
    mlir::Value start = convertScalarIndex(rangeOp.getStart(), loc);
    mlir::Value stop = convertScalarIndex(rangeOp.getStop(), loc);
    mlir::Value step = createIndex(loc, 1);

    if (mlir::Value rangeStep = rangeOp.getStep()) {
      step = lookup(rangeStep);

      if (!step) {
        return nullptr;
      }

      step = castTo(step, builder.getIndexType(), loc);
    }

    if (!start || !stop) {
      return nullptr;
    }

    return builder.create<mlir::bmodelica::RangeBoundedOp>(loc, rangeType,
                                                           start, stop, step);
  }

  auto values = evaluator->evaluateVector(index);
  std::optional<Progression> progression;

  if (values) {
    progression = getProgression(*values);
  }

  if (!progression) {
    mlir::emitError(loc) << "vector subscripts are supported only if they are "
                            "ranges";

    return nullptr;
  }

  // Enumeration values are represented by their ordinals, starting from one.
  if (mlir::isa<mlir::modelica::EnumerationType>(
          mlir::getElementTypeOrSelf(index.getType()))) {
    --progression->from;
    --progression->to;
  }

  // The bounds are created in order, as the evaluation order of the arguments
  // is unspecified.
  mlir::Value from = createIndex(loc, progression->from);
  mlir::Value to = createIndex(loc, progression->to);
  mlir::Value step = createIndex(loc, progression->step);

  return builder.create<mlir::bmodelica::RangeBoundedOp>(loc, rangeType, from,
                                                         to, step);
}

mlir::Value Converter::convertIterable(mlir::Value vector, mlir::Location loc) {
  auto vectorType = mlir::cast<mlir::RankedTensorType>(vector.getType());
  mlir::Type elementType = convertType(vectorType.getElementType(), loc);

  if (!elementType) {
    return nullptr;
  }

  if (!mlir::isa<mlir::bmodelica::IntegerType>(elementType)) {
    mlir::emitError(loc) << "iterations are supported only on Integer ranges";
    return nullptr;
  }

  auto rangeType =
      mlir::bmodelica::RangeType::get(builder.getContext(), elementType);

  if (auto rangeOp = vector.getDefiningOp<mlir::modelica::RangeOp>()) {
    mlir::Value start = lookup(rangeOp.getStart());
    mlir::Value stop = lookup(rangeOp.getStop());
    mlir::Value step;

    if (mlir::Value rangeStep = rangeOp.getStep()) {
      step = lookup(rangeStep);
    } else {
      step = builder.create<mlir::bmodelica::ConstantOp>(
          loc, mlir::bmodelica::IntegerAttr::get(builder.getContext(), 1));
    }

    if (!start || !stop || !step) {
      return nullptr;
    }

    return builder.create<mlir::bmodelica::RangeBoundedOp>(loc, rangeType,
                                                           start, stop, step);
  }

  auto values = evaluator->evaluateVector(vector);
  std::optional<Progression> progression;

  if (values) {
    progression = getProgression(*values);
  }

  if (!progression) {
    mlir::emitError(loc)
        << "iterations are supported only on ranges and on vectors forming "
           "arithmetic progressions known at compile time";

    return nullptr;
  }

  auto createInteger = [&](int64_t value) -> mlir::Value {
    return builder.create<mlir::bmodelica::ConstantOp>(
        loc, mlir::bmodelica::IntegerAttr::get(builder.getContext(), value));
  };

  // The bounds are created in order, as the evaluation order of the arguments
  // is unspecified.
  mlir::Value from = createInteger(progression->from);
  mlir::Value to = createInteger(progression->to);
  mlir::Value step = createInteger(progression->step);

  return builder.create<mlir::bmodelica::RangeBoundedOp>(loc, rangeType, from,
                                                         to, step);
}

mlir::LogicalResult
Converter::convertSubscript(mlir::modelica::SubscriptOp op) {
  mlir::Location loc = op.getLoc();

  // Elements of arrays of records nested within records.
  if (auto it = nestedRecords.find(op.getArray()); it != nestedRecords.end()) {
    NestedRecord nested = it->second;
    llvm::ArrayRef<int64_t> shape =
        mlir::modelica::getShape(op.getArray().getType());

    if (llvm::is_contained(op.getColons(), true) ||
        op.getIndices().size() != shape.size()) {
      return mlir::emitError(op.getLoc())
             << "slices of arrays of records within records "
                "are not supported yet";
    }

    for (mlir::Value index : op.getIndices()) {
      if (mlir::isa<mlir::RankedTensorType>(index.getType())) {
        return mlir::emitError(op.getLoc())
               << "slices of arrays of records within records "
                  "are not supported yet";
      }

      mlir::Value converted = convertScalarIndex(index, loc);

      if (!converted) {
        return mlir::failure();
      }

      nested.indices.push_back(converted);
    }

    llvm::append_range(nested.indexedShape, shape);
    nestedRecords[op.getResult()] = nested;
    return mlir::success();
  }

  mlir::Value array = lookup(op.getArray());

  if (!array) {
    return mlir::failure();
  }

  llvm::SmallVector<mlir::Value> subscripts;
  bool allScalar = true;
  auto indices = op.getIndices();
  size_t nextIndex = 0;

  for (bool isColon : op.getColons()) {
    if (isColon) {
      allScalar = false;

      subscripts.push_back(builder.create<mlir::bmodelica::RangeUnboundedOp>(
          loc, mlir::bmodelica::RangeType::get(builder.getContext(),
                                               builder.getIndexType())));

      continue;
    }

    mlir::Value index = indices[nextIndex++];
    mlir::Value converted;

    if (mlir::isa<mlir::RankedTensorType>(index.getType())) {
      allScalar = false;
      converted = convertVectorIndex(index, loc);
    } else {
      converted = convertScalarIndex(index, loc);
    }

    if (!converted) {
      return mlir::failure();
    }

    subscripts.push_back(converted);
  }

  auto tensorType = mlir::cast<mlir::RankedTensorType>(array.getType());
  mlir::Value result;

  if (allScalar &&
      static_cast<int64_t>(subscripts.size()) == tensorType.getRank()) {
    result = builder.create<mlir::bmodelica::TensorExtractOp>(loc, array,
                                                              subscripts);
  } else {
    result =
        builder.create<mlir::bmodelica::TensorViewOp>(loc, array, subscripts);
  }

  mapping.map(op.getResult(), result);
  return mlir::success();
}

mlir::LogicalResult Converter::convertIfExpr(mlir::modelica::IfExprOp op) {
  mlir::Location loc = op.getLoc();
  mlir::Value condition = lookup(op.getCondition());
  mlir::Type resultType = convertType(op.getResult().getType(), loc);

  if (!condition || !resultType) {
    return mlir::failure();
  }

  // Both the values are computed, and the selected one is used.
  auto thenValues = convertYieldedValues(op.getThenRegion());

  if (mlir::failed(thenValues)) {
    return mlir::failure();
  }

  auto elseValues = convertYieldedValues(op.getElseRegion());

  if (mlir::failed(elseValues)) {
    return mlir::failure();
  }

  // Records are selected element by element.
  if (mlir::isa<mlir::bmodelica::RecordType>(resultType)) {
    llvm::SmallVector<std::pair<std::string, mlir::Type>> leaves;
    getRecordLeaves(op.getResult().getType(), leaves);
    llvm::SmallVector<mlir::Value> values;

    for (const auto &[path, type] : leaves) {
      mlir::Type leafType = convertType(type, loc);

      if (!leafType) {
        return mlir::failure();
      }

      mlir::StringAttr name = builder.getStringAttr(path);

      mlir::Value thenValue = builder.create<mlir::bmodelica::ComponentGetOp>(
          loc, leafType, (*thenValues)[0], name);

      mlir::Value elseValue = builder.create<mlir::bmodelica::ComponentGetOp>(
          loc, leafType, (*elseValues)[0], name);

      values.push_back(builder
                           .create<mlir::bmodelica::SelectOp>(
                               loc, leafType, condition, thenValue, elseValue)
                           .getResult(0));
    }

    mapping.map(op.getResult(), builder.create<mlir::bmodelica::RecordCreateOp>(
                                    loc, resultType, values));

    return mlir::success();
  }

  if (mlir::isa<mlir::bmodelica::RecordType>(
          mlir::getElementTypeOrSelf(resultType))) {
    return mlir::emitError(op.getLoc())
           << "if-expressions selecting arrays of records are not supported";
  }

  auto selectOp = builder.create<mlir::bmodelica::SelectOp>(
      loc, resultType, condition, castTo((*thenValues)[0], resultType, loc),
      castTo((*elseValues)[0], resultType, loc));

  mapping.map(op.getResult(), selectOp.getResult(0));
  return mlir::success();
}

mlir::LogicalResult
Converter::getElements(mlir::Value value, mlir::Type elementType,
                       mlir::Location loc,
                       llvm::SmallVectorImpl<mlir::Value> &elements) {
  auto tensorType = mlir::dyn_cast<mlir::RankedTensorType>(value.getType());

  if (!tensorType) {
    elements.push_back(castTo(value, elementType, loc));
    return mlir::success();
  }

  if (!tensorType.hasStaticShape()) {
    return mlir::emitError(loc)
           << "arrays with dimensions not known at compile time are not "
              "supported within array constructors";
  }

  llvm::ArrayRef<int64_t> shape = tensorType.getShape();
  llvm::SmallVector<int64_t> position(shape.size(), 0);

  for (int64_t i = 0, e = tensorType.getNumElements(); i < e; ++i) {
    llvm::SmallVector<mlir::Value> indices;

    for (int64_t index : position) {
      indices.push_back(createIndex(loc, index));
    }

    mlir::Value element =
        builder.create<mlir::bmodelica::TensorExtractOp>(loc, value, indices);

    elements.push_back(castTo(element, elementType, loc));

    // Advance the position in row-major order.
    for (size_t dim = shape.size(); dim-- > 0;) {
      if (++position[dim] < shape[dim]) {
        break;
      }

      position[dim] = 0;
    }
  }

  return mlir::success();
}

mlir::LogicalResult Converter::convertArray(mlir::modelica::ArrayOp op) {
  mlir::Location loc = op.getLoc();
  auto resultType = mlir::dyn_cast_or_null<mlir::RankedTensorType>(
      convertType(op.getResult().getType(), loc));

  if (!resultType) {
    return mlir::failure();
  }

  if (!resultType.hasStaticShape()) {
    return mlir::emitError(op.getLoc())
           << "arrays with dimensions not known at compile "
              "time are not supported";
  }

  llvm::SmallVector<mlir::Value> elements;

  for (mlir::Value value : op.getValues()) {
    mlir::Value converted = lookup(value);

    if (!converted ||
        mlir::failed(getElements(converted, resultType.getElementType(), loc,
                                 elements))) {
      return mlir::failure();
    }
  }

  mapping.map(op.getResult(),
              builder
                  .create<mlir::bmodelica::TensorFromElementsOp>(
                      loc, resultType, elements)
                  .getResult());

  return mlir::success();
}

mlir::LogicalResult Converter::convertArrayFor(mlir::modelica::ArrayForOp op) {
  mlir::Location loc = op.getLoc();
  auto resultType = mlir::dyn_cast_or_null<mlir::RankedTensorType>(
      convertType(op.getResult().getType(), loc));

  if (!resultType) {
    return mlir::failure();
  }

  // Arrays known at compile time become constants.
  if (resultType.hasStaticShape()) {
    if (mlir::Attribute value = evaluator->evaluate(op.getResult())) {
      mlir::TypedAttr attr = convertAttribute(value, loc);

      if (!attr) {
        return mlir::failure();
      }

      mapping.map(
          op.getResult(),
          builder.create<mlir::bmodelica::ConstantOp>(loc, attr).getResult());

      return mlir::success();
    }
  }

  // Otherwise, the array is built element by element.
  llvm::SmallVector<llvm::SmallVector<mlir::Attribute>> ranges;

  for (mlir::Value range : op.getRanges()) {
    auto values = evaluator->evaluateVector(range);

    if (!values) {
      return mlir::emitError(op.getLoc())
             << "the iteration ranges of array constructors "
                "must be known at compile time";
    }

    ranges.push_back(std::move(*values));
  }

  mlir::Block &body = op.getBody().front();
  llvm::SmallVector<mlir::Value> elements;

  // The last iterator varies along the outermost dimension.
  std::function<mlir::LogicalResult(size_t)> unroll =
      [&](size_t depth) -> mlir::LogicalResult {
    if (depth == 0) {
      auto values = convertYieldedValues(op.getBody());

      if (mlir::failed(values)) {
        return mlir::failure();
      }

      return getElements((*values)[0], resultType.getElementType(), loc,
                         elements);
    }

    mlir::BlockArgument iterator = body.getArgument(depth - 1);

    for (mlir::Attribute value : ranges[depth - 1]) {
      evaluator->setValue(iterator, value);

      if (mlir::failed(unroll(depth - 1))) {
        return mlir::failure();
      }
    }

    evaluator->eraseValue(iterator);
    return mlir::success();
  };

  if (mlir::failed(unroll(ranges.size()))) {
    return mlir::failure();
  }

  if (!resultType.hasStaticShape()) {
    llvm::SmallVector<int64_t> shape;

    for (const auto &range : llvm::reverse(ranges)) {
      shape.push_back(static_cast<int64_t>(range.size()));
    }

    auto yieldedType = mlir::dyn_cast<mlir::RankedTensorType>(
        mlir::cast<mlir::modelica::YieldOp>(body.getTerminator())
            .getValues()[0]
            .getType());

    if (yieldedType) {
      if (!yieldedType.hasStaticShape()) {
        return mlir::emitError(op.getLoc())
               << "arrays with dimensions not known at "
                  "compile time are not supported";
      }

      llvm::append_range(shape, yieldedType.getShape());
    }

    resultType = resultType.clone(shape);
  }

  mapping.map(op.getResult(),
              builder
                  .create<mlir::bmodelica::TensorFromElementsOp>(
                      loc, resultType, elements)
                  .getResult());

  return mlir::success();
}

mlir::LogicalResult
Converter::convertReduction(mlir::modelica::ReductionOp op) {
  mlir::Location loc = op.getLoc();
  mlir::Type resultType = convertType(op.getResult().getType(), loc);

  if (!resultType) {
    return mlir::failure();
  }

  if (mlir::isa<mlir::RankedTensorType>(resultType)) {
    return mlir::emitError(op.getLoc())
           << "reductions of arrays are not supported";
  }

  llvm::StringRef action;

  switch (op.getKind()) {
  case mlir::modelica::ReductionKind::sum:
    action = "add";
    break;
  case mlir::modelica::ReductionKind::product:
    action = "mul";
    break;
  case mlir::modelica::ReductionKind::min:
    action = "min";
    break;
  case mlir::modelica::ReductionKind::max:
    action = "max";
    break;
  }

  llvm::SmallVector<mlir::Value> iterables;

  for (mlir::Value range : op.getRanges()) {
    mlir::Value iterable = convertIterable(range, loc);

    if (!iterable) {
      return mlir::failure();
    }

    iterables.push_back(iterable);
  }

  auto bmoReductionOp = builder.create<mlir::bmodelica::ReductionOp>(
      loc, resultType, action, iterables);

  mlir::OpBuilder::InsertionGuard guard(builder);
  builder.setInsertionPointToStart(
      bmoReductionOp.createExpressionBlock(builder));

  for (auto [argument, induction] :
       llvm::zip_equal(op.getBody().front().getArguments(),
                       bmoReductionOp.getInductions())) {
    mapping.map(argument, induction);
  }

  auto values = convertYieldedValues(op.getBody());

  if (mlir::failed(values)) {
    return mlir::failure();
  }

  builder.create<mlir::bmodelica::YieldOp>(
      loc, castTo((*values)[0], resultType, loc));
  mapping.map(op.getResult(), bmoReductionOp.getResult());
  return mlir::success();
}

mlir::LogicalResult Converter::convertCall(mlir::modelica::CallOp op) {
  mlir::Location loc = op.getLoc();
  llvm::SmallVector<mlir::Value> args;
  llvm::SmallVector<mlir::Type> resultTypes;

  for (mlir::Value arg : op.getArgs()) {
    mlir::Value converted = lookup(arg);

    if (!converted) {
      return mlir::failure();
    }

    args.push_back(converted);
  }

  for (mlir::Type type : op.getResultTypes()) {
    mlir::Type converted = convertType(type, loc);

    if (!converted) {
      return mlir::failure();
    }

    resultTypes.push_back(converted);
  }

  auto orderedArgs =
      orderCallArguments(op, op.getCallee(), args, op.getArgNames());

  if (mlir::failed(orderedArgs)) {
    return mlir::failure();
  }

  // The scalar arguments are converted to the types of the inputs, as the
  // inlining of the functions replaces the inputs with the arguments.
  if (mlir::modelica::FunctionOp functionOp =
          functions.lookup(op.getCallee().getRootReference())) {
    size_t position = 0;

    for (auto variableOp :
         functionOp.getBody()->getOps<mlir::modelica::VariableOp>()) {
      if (variableOp.getCausality() != mlir::modelica::Causality::input) {
        continue;
      }

      if (position >= orderedArgs->size()) {
        break;
      }

      mlir::Value &arg = (*orderedArgs)[position++];

      if (!arg || !mlir::modelica::isSimpleType(variableOp.getType())) {
        continue;
      }

      mlir::Type inputType = convertType(variableOp.getType(), loc);

      if (!inputType) {
        return mlir::failure();
      }

      arg = castTo(arg, inputType, loc);
    }
  }

  auto callOp = builder.create<mlir::bmodelica::CallOp>(
      loc, op.getCallee(), resultTypes, *orderedArgs);

  for (auto [oldResult, newResult] :
       llvm::zip_equal(op.getResults(), callOp.getResults())) {
    mapping.map(oldResult, newResult);
  }

  return mlir::success();
}

mlir::FailureOr<llvm::SmallVector<mlir::Value>>
Converter::orderCallArguments(mlir::Operation *op, mlir::SymbolRefAttr callee,
                              mlir::ValueRange args,
                              std::optional<mlir::ArrayAttr> names) {
  llvm::SmallVector<mlir::Value> result(args.begin(), args.end());

  if (!names || names->empty()) {
    return result;
  }

  mlir::modelica::FunctionOp functionOp =
      functions.lookup(callee.getRootReference());

  if (!functionOp) {
    return mlir::emitError(op->getLoc()) << "unknown function " << callee;
  }

  llvm::SmallVector<llvm::StringRef> inputs;
  llvm::SmallVector<mlir::modelica::VariableOp> inputOps;

  for (auto variableOp :
       functionOp.getBody()->getOps<mlir::modelica::VariableOp>()) {
    if (variableOp.getCausality() == mlir::modelica::Causality::input) {
      inputs.push_back(variableOp.getSymName());
      inputOps.push_back(variableOp);
    }
  }

  size_t numPositional = args.size() - names->size();
  llvm::SmallVector<mlir::Value> ordered(inputs.size(), nullptr);

  for (size_t i = 0; i < numPositional; ++i) {
    ordered[i] = args[i];
  }

  for (auto [name, arg] :
       llvm::zip_equal(names->getAsValueRange<mlir::StringAttr>(),
                       args.drop_front(numPositional))) {
    auto it = llvm::find(inputs, name);

    if (it == inputs.end()) {
      return mlir::emitError(op->getLoc())
             << "unknown input " << name << " of function " << callee;
    }

    ordered[std::distance(inputs.begin(), it)] = arg;
  }

  // The missing trailing arguments get their default values.
  while (!ordered.empty() && !ordered.back()) {
    ordered.pop_back();
  }

  // The missing arguments followed by other ones get their default values,
  // if they are known at compile time.
  for (auto [arg, inputOp] : llvm::zip(ordered, inputOps)) {
    if (arg) {
      continue;
    }

    mlir::Attribute value;

    if (mlir::Value binding = inputOp.getBinding()) {
      value = mlir::modelica::ExpressionInterpreter().evaluate(binding);
    }

    mlir::TypedAttr attr =
        value ? convertAttribute(value, op->getLoc()) : nullptr;

    if (!attr) {
      return mlir::emitError(op->getLoc())
             << "the default value of the input " << inputOp.getSymName()
             << " of function " << callee
             << " must be known at compile time, as it is followed by named "
                "arguments";
    }

    arg = builder.create<mlir::bmodelica::ConstantOp>(op->getLoc(), attr);
  }

  return ordered;
}

mlir::FailureOr<llvm::SmallVector<mlir::Type>>
Converter::getFunctionResultTypes(mlir::SymbolRefAttr callee,
                                  mlir::Location loc) {
  mlir::modelica::FunctionOp functionOp =
      functions.lookup(callee.getRootReference());

  if (!functionOp) {
    return mlir::emitError(loc) << "unknown function " << callee;
  }

  llvm::SmallVector<mlir::Type> result;

  for (auto variableOp :
       functionOp.getBody()->getOps<mlir::modelica::VariableOp>()) {
    if (variableOp.getCausality() == mlir::modelica::Causality::output) {
      mlir::Type type = convertType(variableOp.getType(), loc);

      if (!type) {
        return mlir::failure();
      }

      result.push_back(type);
    }
  }

  return result;
}

//===---------------------------------------------------------------------===//
// Evaluation
//===---------------------------------------------------------------------===//

std::optional<Progression>
Converter::getProgression(llvm::ArrayRef<mlir::Attribute> values) {
  llvm::SmallVector<int64_t> integers;

  for (mlir::Attribute value : values) {
    if (auto intAttr = mlir::dyn_cast<mlir::modelica::IntegerAttr>(value)) {
      integers.push_back(intAttr.getValue());
    } else if (auto enumAttr =
                   mlir::dyn_cast<mlir::modelica::EnumLiteralAttr>(value)) {
      integers.push_back(enumAttr.getOrdinal());
    } else {
      return std::nullopt;
    }
  }

  if (integers.empty()) {
    return std::nullopt;
  }

  if (integers.size() == 1) {
    return Progression{integers[0], integers[0], 1};
  }

  int64_t step = integers[1] - integers[0];

  if (step == 0) {
    return std::nullopt;
  }

  for (size_t i = 2; i < integers.size(); ++i) {
    if (integers[i] - integers[i - 1] != step) {
      return std::nullopt;
    }
  }

  return Progression{integers.front(), integers.back(), step};
}

//===---------------------------------------------------------------------===//
// Pass
//===---------------------------------------------------------------------===//

namespace {
class ModelicaToBaseModelicaConversionPass
    : public mlir::impl::ModelicaToBaseModelicaConversionPassBase<
          ModelicaToBaseModelicaConversionPass> {
public:
  using ModelicaToBaseModelicaConversionPassBase<
      ModelicaToBaseModelicaConversionPass>::
      ModelicaToBaseModelicaConversionPassBase;

  void runOnOperation() override;
};
} // namespace

void ModelicaToBaseModelicaConversionPass::runOnOperation() {
  if (mlir::failed(Converter(getOperation()).run())) {
    return signalPassFailure();
  }
}

namespace mlir {
std::unique_ptr<mlir::Pass> createModelicaToBaseModelicaConversionPass() {
  return std::make_unique<ModelicaToBaseModelicaConversionPass>();
}
} // namespace mlir
