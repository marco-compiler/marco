#include "marco/Dialect/Modelica/Transforms/Flattening.h"
#include "marco/Dialect/Modelica/IR/Dialect.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/TypeUtilities.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Transforms/RegionUtils.h"
#include "llvm/ADT/SetVector.h"
#include <functional>

namespace mlir::modelica {
#define GEN_PASS_DEF_FLATTENINGPASS
#include "marco/Dialect/Modelica/Transforms/Passes.h.inc"
} // namespace mlir::modelica

using namespace ::mlir::modelica;

namespace {
/// Primitive variable of the instance tree.
struct Variable {
  mutable VariableOp op;
  llvm::SmallVector<mlir::Operation *> path;
  std::string name;

  /// Dimensions of the enclosing instances.
  llvm::SmallVector<int64_t> prefixShape;
};

class ModelFlattener {
public:
  explicit ModelFlattener(ModelOp modelOp) : modelOp(modelOp) {}

  mlir::LogicalResult run();

private:
  void collectVariables(mlir::Operation *op,
                        llvm::SmallVectorImpl<mlir::Operation *> &path);

  mlir::LogicalResult createFlatVariable(const Variable &variable,
                                         mlir::OpBuilder &builder);

  /// Copy a value of the modification region of a variable, extending it to
  /// the elements of the enclosing arrays of instances.
  mlir::FailureOr<mlir::Value> copyValue(const Variable &variable,
                                         mlir::Value value, bool isEach,
                                         mlir::OpBuilder &builder);

  /// Get the instantiated record of a record value.
  RecordOp lookupRecord(mlir::Type type);

  /// Create the member of a record value.
  mlir::Value createMember(mlir::OpBuilder &builder, mlir::Location loc,
                           mlir::Value record, VariableOp element);

  /// Expand the equations between records into the equations between their
  /// elements.
  mlir::LogicalResult expandRecordEquations();

  /// Replace the instances of records used as values, such as the arguments
  /// of function calls, with the values built by their constructors.
  mlir::LogicalResult constructRecordValues();

  /// Take the members of the records built by selections and arrays from the
  /// records they are built from.
  void pushMembers();

  mlir::LogicalResult flattenReferences();

private:
  ModelOp modelOp;
  llvm::SmallVector<Variable> variables;
};

void ModelFlattener::collectVariables(
    mlir::Operation *op, llvm::SmallVectorImpl<mlir::Operation *> &path) {
  for (mlir::Operation &nested : op->getRegion(0).front()) {
    if (auto instanceOp = mlir::dyn_cast<InstanceOp>(nested)) {
      path.push_back(instanceOp);
      collectVariables(instanceOp, path);
      path.pop_back();
      continue;
    }

    if (auto variableOp = mlir::dyn_cast<VariableOp>(nested)) {
      Variable &variable = variables.emplace_back();
      variable.op = variableOp;
      variable.path.assign(path.begin(), path.end());

      for (mlir::Operation *pathOp : path) {
        auto instanceOp = mlir::cast<InstanceOp>(pathOp);
        variable.name += instanceOp.getSymName().str() + ".";
        llvm::append_range(variable.prefixShape, instanceOp.getShape());
      }

      variable.name += variableOp.getSymName().str();
    }
  }
}

/// Get whether a value computed within a region depends on the arguments of
/// the region.
bool dependsOnArguments(mlir::Value value, mlir::Block *block) {
  llvm::SmallVector<mlir::Value> worklist = {value};
  llvm::DenseSet<mlir::Value> visited;

  while (!worklist.empty()) {
    mlir::Value current = worklist.pop_back_val();

    if (!visited.insert(current).second) {
      continue;
    }

    if (auto argument = mlir::dyn_cast<mlir::BlockArgument>(current)) {
      if (argument.getOwner() == block) {
        return true;
      }

      continue;
    }

    mlir::Operation *op = current.getDefiningOp();
    llvm::append_range(worklist, op->getOperands());

    llvm::SetVector<mlir::Value> usedValues;

    for (mlir::Region &region : op->getRegions()) {
      mlir::getUsedValuesDefinedAbove(region, usedValues);
    }

    llvm::append_range(worklist, usedValues);
  }

  return false;
}

/// Clone the operations computing a value, together with the ones they
/// depend on.
mlir::Value cloneValue(mlir::Value value, mlir::OpBuilder &builder,
                       mlir::IRMapping &mapping) {
  if (mlir::Value mapped = mapping.lookupOrNull(value)) {
    return mapped;
  }

  mlir::Operation *op = value.getDefiningOp();
  llvm::SetVector<mlir::Value> usedValues;
  usedValues.insert(op->getOperands().begin(), op->getOperands().end());

  for (mlir::Region &region : op->getRegions()) {
    mlir::getUsedValuesDefinedAbove(region, usedValues);
  }

  for (mlir::Value used : usedValues) {
    cloneValue(used, builder, mapping);
  }

  builder.clone(*op, mapping);
  return mapping.lookup(value);
}

mlir::FailureOr<mlir::Value>
ModelFlattener::copyValue(const Variable &variable, mlir::Value value,
                          bool isEach, mlir::OpBuilder &builder) {
  mlir::MLIRContext *context = builder.getContext();
  mlir::Location loc = value.getLoc();
  mlir::Block *block = &variable.op.getModificationRegion().front();
  llvm::ArrayRef<int64_t> shape = getShape(variable.op.getType());

  // Values given with 'each' apply to all the elements of the variable.
  auto expandEach = [&](mlir::Value element) -> mlir::Value {
    if (!isEach || shape.empty()) {
      return element;
    }

    llvm::SmallVector<mlir::Value> sizes;

    for (int64_t size : shape) {
      sizes.push_back(
          builder.create<ConstantOp>(loc, IntegerAttr::get(context, size)));
    }

    return builder.create<FillOp>(loc, element, sizes);
  };

  if (!dependsOnArguments(value, block)) {
    mlir::IRMapping mapping;
    mlir::Value result = cloneValue(value, builder, mapping);

    if (isEach || variable.prefixShape.empty()) {
      return result;
    }

    // The same value applies to all the elements of the enclosing arrays.
    llvm::SmallVector<mlir::Value> sizes;

    for (int64_t size : variable.prefixShape) {
      sizes.push_back(
          builder.create<ConstantOp>(loc, IntegerAttr::get(context, size)));
    }

    return builder.create<FillOp>(loc, result, sizes).getResult();
  }

  // Array constructor iterating over the indices of the enclosing arrays.
  // The last iterator varies along the outermost dimension,
  // and thus the iterators are listed in reverse
  // order.
  llvm::SmallVector<mlir::Value> ranges;

  for (int64_t size : llvm::reverse(variable.prefixShape)) {
    auto from = builder.create<ConstantOp>(loc, IntegerAttr::get(context, 0));
    auto to =
        builder.create<ConstantOp>(loc, IntegerAttr::get(context, size - 1));

    ranges.push_back(builder.create<RangeOp>(
        loc, mlir::RankedTensorType::get({size}, IntegerType::get(context)),
        from, to, mlir::Value()));
  }

  llvm::SmallVector<int64_t> resultShape(variable.prefixShape);
  llvm::SmallVector<int64_t> elementShape;

  if (isEach) {
    elementShape.assign(shape.begin(), shape.end());
  } else {
    elementShape.append(getShape(value.getType()).begin(),
                        getShape(value.getType()).end());
  }

  resultShape.append(elementShape.begin(), elementShape.end());

  auto arrayForOp = builder.create<ArrayForOp>(
      loc,
      mlir::RankedTensorType::get(resultShape,
                                  mlir::getElementTypeOrSelf(value.getType())),
      ranges);

  mlir::OpBuilder::InsertionGuard guard(builder);

  llvm::SmallVector<mlir::Type> argTypes(ranges.size(),
                                         IntegerType::get(context));
  llvm::SmallVector<mlir::Location> argLocs(ranges.size(), loc);

  mlir::Block *body =
      builder.createBlock(&arrayForOp.getBody(), {}, argTypes, argLocs);

  mlir::IRMapping mapping;

  for (auto [i, argument] : llvm::enumerate(block->getArguments())) {
    mapping.map(argument, body->getArgument(ranges.size() - 1 - i));
  }

  mlir::Value element = expandEach(cloneValue(value, builder, mapping));
  builder.create<YieldOp>(loc, element);
  return arrayForOp.getResult();
}

mlir::LogicalResult
ModelFlattener::createFlatVariable(const Variable &variable,
                                   mlir::OpBuilder &builder) {
  mlir::MLIRContext *context = builder.getContext();
  VariableOp variableOp = variable.op;

  llvm::SmallVector<int64_t> shape(variable.prefixShape);
  llvm::append_range(shape, getShape(variableOp.getType()));

  auto flatOp = builder.create<VariableOp>(
      variableOp.getLoc(), variable.name,
      getValueType(shape, mlir::getElementTypeOrSelf(variableOp.getType())));

  flatOp.setVariabilityAttr(variableOp.getVariabilityAttr());
  flatOp.setAccess(variableOp.getAccess());
  flatOp.setDescriptionAttr(variableOp.getDescriptionAttr());

  // The inputs and outputs of the model are the top-level ones, and the
  // ones of the top-level connectors and records, including the records
  // within them.
  bool isInterface =
      llvm::all_of(llvm::enumerate(variable.path), [&](const auto &entry) {
        auto instanceOp = mlir::cast<InstanceOp>(entry.value());

        return (entry.index() == 0 && instanceOp.getConnector()) ||
               lookupRecord(instanceOp.getType());
      });

  if (isInterface) {
    flatOp.setCausalityAttr(variableOp.getCausalityAttr());
  }

  mlir::Region &region = variableOp.getModificationRegion();

  if (region.empty()) {
    return mlir::success();
  }

  if (variable.prefixShape.empty()) {
    flatOp.getModificationRegion().takeBody(region);
    return mlir::success();
  }

  mlir::OpBuilder regionBuilder(context);
  regionBuilder.setInsertionPointToStart(
      &flatOp.getModificationRegion().emplaceBlock());

  for (mlir::Operation &op : region.front()) {
    if (auto bindOp = mlir::dyn_cast<BindOp>(op)) {
      auto value = copyValue(variable, bindOp.getValue(), false, regionBuilder);

      if (mlir::failed(value)) {
        return mlir::failure();
      }

      regionBuilder.create<BindOp>(bindOp.getLoc(), *value, false);
      continue;
    }

    auto modifyOp = mlir::dyn_cast<ModifyOp>(op);

    if (!modifyOp || modifyOp.getModificationRegion().empty()) {
      continue;
    }

    mlir::Value nestedValue;

    for (auto nestedBindOp :
         modifyOp.getModificationRegion().front().getOps<BindOp>()) {
      nestedValue = nestedBindOp.getValue();
    }

    if (!nestedValue) {
      continue;
    }

    // Scalar values not depending on the element apply to each element.
    bool keepEach =
        (modifyOp.getEach() || getShape(nestedValue.getType()).empty()) &&
        !dependsOnArguments(nestedValue, &region.front());

    auto flatModifyOp = regionBuilder.create<ModifyOp>(
        modifyOp.getLoc(), modifyOp.getNameAttr(), keepEach, false,
        mlir::StringAttr());

    mlir::OpBuilder nestedBuilder(context);
    nestedBuilder.setInsertionPointToStart(
        &flatModifyOp.getModificationRegion().emplaceBlock());

    mlir::FailureOr<mlir::Value> value = nestedValue;

    if (keepEach) {
      mlir::IRMapping mapping;
      value = cloneValue(nestedValue, nestedBuilder, mapping);
    } else {
      value =
          copyValue(variable, nestedValue, modifyOp.getEach(), nestedBuilder);
    }

    if (mlir::failed(value)) {
      return mlir::failure();
    }

    nestedBuilder.create<BindOp>(modifyOp.getLoc(), *value, false);
  }

  return mlir::success();
}

RecordOp ModelFlattener::lookupRecord(mlir::Type type) {
  auto objectType =
      mlir::dyn_cast<ObjectType>(mlir::getElementTypeOrSelf(type));

  if (!objectType) {
    return nullptr;
  }

  // The instantiated records are top-level operations.
  return mlir::dyn_cast_or_null<RecordOp>(mlir::SymbolTable::lookupSymbolIn(
      modelOp->getParentOp(), objectType.getClassName()));
}

/// Erase the unused values computed within a block, such as the records whose
/// members have been taken from the records they are built from.
static void eraseUnusedValues(mlir::Block &block) {
  auto isPure = [](mlir::Operation *op) {
    if (mlir::isMemoryEffectFree(op) ||
        mlir::isa<IfExprOp, ArrayForOp, ArrayOp, FillOp, MemberOp, SubscriptOp>(
            op)) {
      return true;
    }

    // The constructors of the records.
    if (auto callOp = mlir::dyn_cast<CallOp>(op);
        callOp && callOp->getNumResults() == 1) {
      auto objectType = mlir::dyn_cast<ObjectType>(
          mlir::getElementTypeOrSelf(callOp->getResult(0).getType()));

      if (!objectType) {
        return false;
      }

      auto moduleOp = callOp->getParentOfType<mlir::ModuleOp>();
      auto recordOp =
          mlir::dyn_cast_or_null<RecordOp>(mlir::SymbolTable::lookupSymbolIn(
              moduleOp, objectType.getClassName()));

      return recordOp && recordOp.getConstructorAttr() == callOp.getCallee();
    }

    return false;
  };

  bool changed = true;

  while (changed) {
    changed = false;

    for (mlir::Operation &op :
         llvm::make_early_inc_range(llvm::reverse(block.getOperations()))) {
      if (!op.hasTrait<mlir::OpTrait::IsTerminator>() && op.use_empty() &&
          isPure(&op)) {
        op.erase();
        changed = true;
      }
    }
  }
}

mlir::Value ModelFlattener::createMember(mlir::OpBuilder &builder,
                                         mlir::Location loc, mlir::Value record,
                                         VariableOp element) {
  // Members of arrays of records are arrays.
  llvm::SmallVector<int64_t> shape(getShape(record.getType()));
  llvm::append_range(shape, getShape(element.getType()));

  mlir::Type type =
      getValueType(shape, mlir::getElementTypeOrSelf(element.getType()));

  // The members are taken from the values the record is built from, so that
  // arrays of records and selections of records are not needed.
  if (auto ifExprOp = record.getDefiningOp<IfExprOp>()) {
    auto newIfExprOp =
        builder.create<IfExprOp>(loc, type, ifExprOp.getCondition());

    for (auto [region, newRegion] :
         llvm::zip(ifExprOp->getRegions(), newIfExprOp->getRegions())) {
      mlir::IRMapping mapping;
      region.cloneInto(&newRegion, mapping);
      auto yieldOp = mlir::cast<YieldOp>(newRegion.front().getTerminator());
      mlir::OpBuilder nestedBuilder(yieldOp);

      yieldOp->setOperand(
          0, createMember(nestedBuilder, loc, yieldOp->getOperand(0), element));

      eraseUnusedValues(newRegion.front());
    }

    return newIfExprOp.getResult();
  }

  if (auto arrayForOp = record.getDefiningOp<ArrayForOp>()) {
    auto newArrayForOp =
        builder.create<ArrayForOp>(loc, type, arrayForOp.getRanges());

    mlir::IRMapping mapping;
    arrayForOp.getBody().cloneInto(&newArrayForOp.getBody(), mapping);

    auto yieldOp =
        mlir::cast<YieldOp>(newArrayForOp.getBody().front().getTerminator());

    mlir::OpBuilder nestedBuilder(yieldOp);

    yieldOp->setOperand(
        0, createMember(nestedBuilder, loc, yieldOp->getOperand(0), element));

    eraseUnusedValues(newArrayForOp.getBody().front());
    return newArrayForOp.getResult();
  }

  if (auto arrayOp = record.getDefiningOp<ArrayOp>()) {
    llvm::SmallVector<mlir::Value> values;

    for (mlir::Value value : arrayOp->getOperands()) {
      values.push_back(createMember(builder, loc, value, element));
    }

    return builder.create<ArrayOp>(loc, type, values).getResult();
  }

  if (auto fillOp = record.getDefiningOp<FillOp>()) {
    mlir::Value value = createMember(builder, loc, fillOp.getValue(), element);
    return builder.create<FillOp>(loc, type, value, fillOp.getSizes())
        .getResult();
  }

  return builder.create<MemberOp>(loc, type, record, element.getSymName());
}

mlir::LogicalResult ModelFlattener::expandRecordEquations() {
  // Equations and assignments, whose sides are the operands of the
  // terminators of their bodies.
  llvm::SmallVector<mlir::Operation *> sidesOps;

  modelOp.walk([&](mlir::Operation *op) {
    if (mlir::isa<EquationSidesOp, AssignmentSidesOp>(op)) {
      sidesOps.push_back(op);
    }
  });

  for (mlir::Operation *sidesOp : sidesOps) {
    bool isAssignment = mlir::isa<AssignmentSidesOp>(sidesOp);
    mlir::ValueRange lhsValues;
    mlir::ValueRange rhsValues;

    if (auto assignmentSidesOp = mlir::dyn_cast<AssignmentSidesOp>(sidesOp)) {
      lhsValues = assignmentSidesOp.getDestinations();
      rhsValues = assignmentSidesOp.getValues();
    } else {
      auto equationSidesOp = mlir::cast<EquationSidesOp>(sidesOp);
      lhsValues = equationSidesOp.getLhsValues();
      rhsValues = equationSidesOp.getRhsValues();
    }

    auto isRecord = [&](mlir::Value value) {
      return static_cast<bool>(lookupRecord(value.getType()));
    };

    if (llvm::none_of(lhsValues, isRecord) &&
        llvm::none_of(rhsValues, isRecord)) {
      continue;
    }

    mlir::OpBuilder builder(sidesOp);
    mlir::Location loc = sidesOp->getLoc();
    llvm::SmallVector<mlir::Value> lhs;
    llvm::SmallVector<mlir::Value> rhs;

    // The records must have the same elements.
    std::function<mlir::LogicalResult(mlir::Value, mlir::Value)> expand =
        [&](mlir::Value lhsValue, mlir::Value rhsValue) -> mlir::LogicalResult {
      RecordOp lhsRecord = lookupRecord(lhsValue.getType());
      RecordOp rhsRecord = lookupRecord(rhsValue.getType());

      if (!lhsRecord && !rhsRecord) {
        lhs.push_back(lhsValue);
        rhs.push_back(rhsValue);
        return mlir::success();
      }

      if (!lhsRecord || !rhsRecord) {
        return mlir::emitError(sidesOp->getLoc())
               << "a record can be equal only to a record, but got "
               << lhsValue.getType() << " and " << rhsValue.getType();
      }

      auto lhsElements =
          llvm::to_vector(lhsRecord.getBody()->getOps<VariableOp>());

      auto rhsElements =
          llvm::to_vector(rhsRecord.getBody()->getOps<VariableOp>());

      for (auto [records, elements] :
           {std::pair(std::pair(lhsRecord, rhsRecord), rhsElements),
            std::pair(std::pair(rhsRecord, lhsRecord), lhsElements)}) {
        for (VariableOp element : elements) {
          if (!mlir::SymbolTable::lookupSymbolIn(records.first,
                                                 element.getSymName())) {
            return mlir::emitError(sidesOp->getLoc())
                   << "the records '" << lhsRecord.getSymName() << "' and '"
                   << rhsRecord.getSymName()
                   << "' have different elements: the record '"
                   << records.first.getSymName() << "' has no element '"
                   << element.getSymName() << "'";
          }
        }
      }

      for (VariableOp lhsElement : lhsElements) {
        auto rhsElement =
            mlir::cast<VariableOp>(mlir::SymbolTable::lookupSymbolIn(
                rhsRecord, lhsElement.getSymName()));

        // The members are created in order, as the evaluation order of the
        // arguments is unspecified.
        mlir::Value lhsMember =
            createMember(builder, loc, lhsValue, lhsElement);
        mlir::Value rhsMember =
            createMember(builder, loc, rhsValue, rhsElement);

        if (mlir::failed(expand(lhsMember, rhsMember))) {
          return mlir::failure();
        }
      }

      return mlir::success();
    };

    if (lhsValues.size() != rhsValues.size()) {
      return mlir::emitError(sidesOp->getLoc())
             << "records can't be the results of "
                "functions with multiple outputs yet";
    }

    for (auto [lhsValue, rhsValue] : llvm::zip_equal(lhsValues, rhsValues)) {
      if (mlir::failed(expand(lhsValue, rhsValue))) {
        return mlir::failure();
      }
    }

    llvm::SmallVector<mlir::Value> oldValues(lhsValues);
    llvm::append_range(oldValues, rhsValues);

    if (isAssignment) {
      builder.create<AssignmentSidesOp>(loc, lhs, rhs);
      sidesOp->erase();
    } else {
      auto equationSidesOp = mlir::cast<EquationSidesOp>(sidesOp);
      mlir::Operation *oldLhsSide = equationSidesOp.getLhs().getDefiningOp();
      mlir::Operation *oldRhsSide = equationSidesOp.getRhs().getDefiningOp();

      mlir::Value lhsSide = builder.create<EquationSideOp>(loc, lhs);
      mlir::Value rhsSide = builder.create<EquationSideOp>(loc, rhs);
      builder.create<EquationSidesOp>(loc, lhsSide, rhsSide);

      sidesOp->erase();
      oldLhsSide->erase();
      oldRhsSide->erase();
    }

    // Erase the record values that are now unused.
    llvm::SmallVector<mlir::Operation *> worklist;

    for (mlir::Value value : oldValues) {
      if (mlir::Operation *op = value.getDefiningOp()) {
        worklist.push_back(op);
      }
    }

    while (!worklist.empty()) {
      mlir::Operation *op = worklist.pop_back_val();

      if (!op->use_empty() ||
          (!mlir::isMemoryEffectFree(op) &&
           !mlir::isa<IfExprOp, ArrayForOp, MemberOp, SubscriptOp>(op))) {
        continue;
      }

      for (mlir::Value operand : op->getOperands()) {
        if (mlir::Operation *operandOp = operand.getDefiningOp()) {
          worklist.push_back(operandOp);
        }
      }

      op->erase();
    }
  }

  return mlir::success();
}

/// Get whether a value refers to an instance, that is it is computed by a
/// chain of references, members and subscripts.
static bool isInstanceReference(mlir::Value value) {
  while (mlir::Operation *op = value.getDefiningOp()) {
    if (mlir::isa<RefOp>(op)) {
      return true;
    }

    if (auto memberOp = mlir::dyn_cast<MemberOp>(op)) {
      value = memberOp.getObject();
    } else if (auto subscriptOp = mlir::dyn_cast<SubscriptOp>(op)) {
      value = subscriptOp.getArray();
    } else {
      return false;
    }
  }

  return false;
}

mlir::LogicalResult ModelFlattener::constructRecordValues() {
  llvm::SmallVector<mlir::Value> values;

  modelOp.walk([&](mlir::Operation *op) {
    if (!mlir::isa<RefOp, MemberOp, SubscriptOp>(op)) {
      return;
    }

    mlir::Value result = op->getResult(0);

    if (!lookupRecord(result.getType()) || !isInstanceReference(result)) {
      return;
    }

    // Uses accessing the elements are flattened.
    bool usedAsValue =
        llvm::any_of(result.getUsers(), [](mlir::Operation *user) {
          return !mlir::isa<MemberOp, SubscriptOp>(user);
        });

    if (usedAsValue) {
      values.push_back(result);
    }
  });

  std::function<mlir::FailureOr<mlir::Value>(mlir::OpBuilder &, mlir::Value)>
      construct = [&](mlir::OpBuilder &builder,
                      mlir::Value value) -> mlir::FailureOr<mlir::Value> {
    mlir::Location loc = value.getLoc();
    RecordOp recordOp = lookupRecord(value.getType());
    llvm::ArrayRef<int64_t> shape = getShape(value.getType());

    // Arrays of records are built element by element, by an array
    // constructor iterating over the indices. The last iterator varies along
    // the outermost dimension, and thus the iterators are listed in reverse
    // order.
    if (!shape.empty()) {
      mlir::MLIRContext *context = builder.getContext();
      llvm::SmallVector<mlir::Value> ranges;

      for (int64_t size : llvm::reverse(shape)) {
        auto from =
            builder.create<ConstantOp>(loc, IntegerAttr::get(context, 0));

        auto to = builder.create<ConstantOp>(
            loc, IntegerAttr::get(context, size - 1));

        ranges.push_back(builder.create<RangeOp>(
            loc, mlir::RankedTensorType::get({size}, IntegerType::get(context)),
            from, to, mlir::Value()));
      }

      auto arrayForOp =
          builder.create<ArrayForOp>(loc, value.getType(), ranges);

      mlir::OpBuilder::InsertionGuard guard(builder);

      llvm::SmallVector<mlir::Type> argTypes(ranges.size(),
                                             IntegerType::get(context));

      llvm::SmallVector<mlir::Location> argLocs(ranges.size(), loc);

      mlir::Block *body =
          builder.createBlock(&arrayForOp.getBody(), {}, argTypes, argLocs);

      llvm::SmallVector<mlir::Value> indices;

      for (size_t dim = 0; dim < shape.size(); ++dim) {
        indices.push_back(body->getArgument(ranges.size() - 1 - dim));
      }

      mlir::Value element = builder.create<SubscriptOp>(
          loc, mlir::getElementTypeOrSelf(value.getType()), value, indices);

      auto constructed = construct(builder, element);

      if (mlir::failed(constructed)) {
        return mlir::failure();
      }

      builder.create<YieldOp>(loc, *constructed);
      return arrayForOp.getResult();
    }

    auto constructorOp =
        mlir::dyn_cast_or_null<FunctionOp>(mlir::SymbolTable::lookupSymbolIn(
            modelOp->getParentOp(), recordOp.getConstructorAttr()));

    if (!constructorOp) {
      return mlir::emitError(loc) << "the record '" << recordOp.getSymName()
                                  << "' has no constructor";
    }

    llvm::SmallVector<mlir::Value> args;

    for (auto input : constructorOp.getBody()->getOps<VariableOp>()) {
      if (input.getCausality() != Causality::input) {
        continue;
      }

      auto element = mlir::cast<VariableOp>(
          mlir::SymbolTable::lookupSymbolIn(recordOp, input.getSymName()));

      mlir::Value arg = createMember(builder, loc, value, element);

      if (lookupRecord(arg.getType())) {
        auto constructed = construct(builder, arg);

        if (mlir::failed(constructed)) {
          return mlir::failure();
        }

        arg = *constructed;
      }

      args.push_back(arg);
    }

    return builder
        .create<CallOp>(loc, mlir::TypeRange(value.getType()),
                        recordOp.getConstructorAttr(), args, mlir::ArrayAttr())
        .getResult(0);
  };

  for (mlir::Value value : values) {
    mlir::OpBuilder builder(value.getContext());
    builder.setInsertionPointAfterValue(value);
    auto constructed = construct(builder, value);

    if (mlir::failed(constructed)) {
      return mlir::failure();
    }

    value.replaceUsesWithIf(*constructed, [&](mlir::OpOperand &use) {
      return !mlir::isa<MemberOp, SubscriptOp>(use.getOwner()) &&
             !constructed->getDefiningOp()->isAncestor(use.getOwner()) &&
             use.getOwner() != constructed->getDefiningOp();
    });
  }

  return mlir::success();
}

void ModelFlattener::pushMembers() {
  bool changed = true;

  while (changed) {
    changed = false;
    llvm::SmallVector<MemberOp> memberOps;

    modelOp.walk([&](MemberOp memberOp) {
      mlir::Operation *objectOp = memberOp.getObject().getDefiningOp();

      if (mlir::isa_and_nonnull<IfExprOp, ArrayOp, FillOp, ArrayForOp>(
              objectOp) ||
          (mlir::isa_and_nonnull<SubscriptOp>(objectOp) &&
           !isInstanceReference(memberOp.getObject()))) {
        memberOps.push_back(memberOp);
      }
    });

    for (MemberOp memberOp : memberOps) {
      RecordOp recordOp = lookupRecord(memberOp.getObject().getType());

      if (!recordOp) {
        continue;
      }

      auto element = mlir::dyn_cast_or_null<VariableOp>(
          mlir::SymbolTable::lookupSymbolIn(recordOp, memberOp.getMember()));

      if (!element) {
        continue;
      }

      mlir::OpBuilder builder(memberOp);
      mlir::Value object = memberOp.getObject();
      mlir::Value replacement;

      // The member of an element is the element of the member, whose
      // dimensions follow the ones of the array.
      if (auto subscriptOp = object.getDefiningOp<SubscriptOp>()) {
        mlir::Value member = createMember(builder, memberOp.getLoc(),
                                          subscriptOp.getArray(), element);

        replacement = builder.create<SubscriptOp>(
            memberOp.getLoc(), memberOp.getType(), member,
            subscriptOp.getIndices(), subscriptOp.getColonsAttr());
      } else {
        replacement = createMember(builder, memberOp.getLoc(), object, element);
      }

      memberOp.getResult().replaceAllUsesWith(replacement);

      memberOp.erase();

      if (mlir::Operation *objectOp = object.getDefiningOp();
          objectOp && objectOp->use_empty()) {
        objectOp->erase();
      }

      changed = true;
    }
  }
}

mlir::LogicalResult ModelFlattener::flattenReferences() {
  // References to primitive variables through instances, that is member
  // operations producing values of simple types.
  llvm::SmallVector<MemberOp> memberOps;

  modelOp.walk([&](MemberOp memberOp) {
    if (!mlir::isa<ObjectType>(
            mlir::getElementTypeOrSelf(memberOp.getType()))) {
      memberOps.push_back(memberOp);
    }
  });

  for (MemberOp memberOp : memberOps) {
    // Collect the path, from the model to the variable.
    llvm::SmallVector<mlir::Operation *> chain;
    mlir::Value current = memberOp.getResult();

    while (mlir::Operation *definingOp = current.getDefiningOp()) {
      chain.push_back(definingOp);

      if (auto nestedMemberOp = mlir::dyn_cast<MemberOp>(definingOp)) {
        current = nestedMemberOp.getObject();
      } else if (auto subscriptOp = mlir::dyn_cast<SubscriptOp>(definingOp)) {
        current = subscriptOp.getArray();
      } else {
        break;
      }
    }

    std::reverse(chain.begin(), chain.end());
    auto refOp = mlir::dyn_cast<RefOp>(chain.front());

    if (!refOp) {
      // Members of record values, such as the results of function calls,
      // are kept.
      continue;
    }

    if (!refOp.hasSimpleName()) {
      return mlir::emitError(memberOp.getLoc(), "invalid reference");
    }

    // The flattened variable has the dimensions of the enclosing arrays of
    // instances, followed by its own ones. The dimensions of each value of
    // the chain are mapped to the ones of the flattened variable, so that the
    // subscripts apply to the dimensions of the value they are applied to.
    std::string name;
    llvm::SmallVector<bool> colons;
    llvm::DenseMap<size_t, mlir::Value> indexAt;
    llvm::SmallVector<size_t> valueDims;
    mlir::Operation *container = modelOp;
    mlir::Operation *level = nullptr;

    for (mlir::Operation *op : chain) {
      if (auto subscriptOp = mlir::dyn_cast<SubscriptOp>(op)) {
        auto index = subscriptOp.getIndices().begin();
        llvm::SmallVector<size_t> newDims;
        llvm::ArrayRef<bool> subscriptColons = subscriptOp.getColons();

        for (auto [dim, isColon] : llvm::enumerate(subscriptColons)) {
          size_t position = valueDims[dim];

          if (isColon) {
            newDims.push_back(position);
            continue;
          }

          mlir::Value indexValue = *index++;
          colons[position] = false;
          indexAt[position] = indexValue;

          // Vectors of indices keep the dimension.
          if (mlir::isa<mlir::RankedTensorType>(indexValue.getType())) {
            newDims.push_back(position);
          }
        }

        for (size_t dim = subscriptColons.size(); dim < valueDims.size();
             ++dim) {
          newDims.push_back(valueDims[dim]);
        }

        valueDims = std::move(newDims);
        continue;
      }

      llvm::StringRef levelName = mlir::isa<RefOp>(op)
                                      ? mlir::cast<RefOp>(op).getSimpleName()
                                      : mlir::cast<MemberOp>(op).getMember();

      level = mlir::SymbolTable::lookupSymbolIn(container, levelName);

      if (!level) {
        return mlir::emitError(op->getLoc(), "unknown component '")
               << levelName << "'";
      }

      name += (name.empty() ? "" : ".") + levelName.str();
      size_t levelRank;

      if (auto instanceOp = mlir::dyn_cast<InstanceOp>(level)) {
        levelRank = instanceOp.getShape().size();
        container = instanceOp;
      } else {
        levelRank = getShape(mlir::cast<VariableOp>(level).getType()).size();
      }

      for (size_t i = 0; i < levelRank; ++i) {
        valueDims.push_back(colons.size());
        colons.push_back(true);
      }
    }

    // Trailing colons are implicit.
    while (!colons.empty() && colons.back()) {
      colons.pop_back();
    }

    llvm::SmallVector<mlir::Value> indices;

    for (auto [position, isColon] : llvm::enumerate(colons)) {
      if (!isColon) {
        indices.push_back(indexAt[position]);
      }
    }

    auto variableOp = mlir::dyn_cast<VariableOp>(level);

    if (!variableOp) {
      return mlir::emitError(memberOp.getLoc(), "invalid reference");
    }

    mlir::OpBuilder builder(memberOp);
    auto flatVariable = mlir::cast<VariableOp>(
        mlir::SymbolTable::lookupSymbolIn(modelOp, name));

    mlir::Value result =
        builder.create<RefOp>(memberOp.getLoc(), flatVariable.getType(), name);

    if (!colons.empty()) {
      result = builder.create<SubscriptOp>(
          memberOp.getLoc(), memberOp.getType(), result, indices, colons);
    }

    memberOp.getResult().replaceAllUsesWith(result);
    memberOp.erase();
  }

  // Erase the references to the instances, which are now unused.
  bool changed = true;

  while (changed) {
    changed = false;

    modelOp.walk([&](mlir::Operation *op) {
      if (!mlir::isa<RefOp, MemberOp, SubscriptOp>(op) || !op->use_empty()) {
        return;
      }

      if (mlir::isa<ObjectType>(mlir::getElementTypeOrSelf(op->getResult(0)))) {
        op->erase();
        changed = true;
      }
    });
  }

  return mlir::success();
}

mlir::LogicalResult ModelFlattener::run() {
  if (modelOp.walk([](ConnectOp) { return mlir::WalkResult::interrupt(); })
          .wasInterrupted()) {
    return mlir::emitError(modelOp.getLoc(),
                           "the connect-equations must be expanded before "
                           "flattening");
  }

  llvm::SmallVector<mlir::Operation *> path;
  collectVariables(modelOp, path);

  mlir::OpBuilder builder(modelOp.getContext());
  builder.setInsertionPointToStart(modelOp.getBody());

  // The flattened variables are created before removing the instances, as
  // their modifications may refer to the variables of other instances.

  for (const Variable &variable : variables) {
    if (variable.path.empty()) {
      continue;
    }

    if (mlir::failed(createFlatVariable(variable, builder))) {
      return mlir::failure();
    }
  }

  if (mlir::failed(expandRecordEquations())) {
    return mlir::failure();
  }

  pushMembers();

  if (mlir::failed(constructRecordValues()) ||
      mlir::failed(flattenReferences())) {
    return mlir::failure();
  }

  for (auto instanceOp :
       llvm::make_early_inc_range(modelOp.getBody()->getOps<InstanceOp>())) {
    instanceOp.erase();
  }

  // Record values, such as the results of function calls, are kept, while
  // no reference to an instance must be left.
  mlir::WalkResult result = modelOp.walk([&](mlir::Operation *op) {
    for (mlir::Value value : op->getResults()) {
      if (mlir::isa<ObjectType>(mlir::getElementTypeOrSelf(value.getType())) &&
          isInstanceReference(value)) {
        mlir::emitError(op->getLoc(),
                        "unsupported use of an instance as a value");
        return mlir::WalkResult::interrupt();
      }
    }

    return mlir::WalkResult::advance();
  });

  return mlir::failure(result.wasInterrupted());
}

class FlatteningPass final
    : public mlir::modelica::impl::FlatteningPassBase<FlatteningPass> {
public:
  using FlatteningPassBase<FlatteningPass>::FlatteningPassBase;

  void runOnOperation() override {
    for (ModelOp modelOp : getOperation().getOps<ModelOp>()) {
      ModelFlattener flattener(modelOp);

      if (mlir::failed(flattener.run())) {
        return signalPassFailure();
      }
    }
  }
};
} // namespace
