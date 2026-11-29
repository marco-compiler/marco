#include "marco/Codegen/Lowering/BaseModelica/ClassLowerer.h"
#include "marco/Codegen/Lowering/BaseModelica/ClassDependencyGraph.h"

using namespace ::marco;
using namespace ::marco::codegen;
using namespace ::mlir::bmodelica;

namespace marco::codegen::lowering::bmodelica {
ClassLowerer::ClassLowerer(BridgeInterface *bridge) : Lowerer(bridge) {}

void ClassLowerer::declare(const ast::bmodelica::Class &cls) {
  if (auto model = cls.dyn_cast<ast::bmodelica::Model>()) {
    return declare(*model);
  }

  if (auto package = cls.dyn_cast<ast::bmodelica::Package>()) {
    return declare(*package);
  }

  if (auto function = cls.dyn_cast<ast::bmodelica::PartialDerFunction>()) {
    return declare(*function);
  }

  if (auto record = cls.dyn_cast<ast::bmodelica::Record>()) {
    return declare(*record);
  }

  if (auto standardFunction =
          cls.dyn_cast<ast::bmodelica::StandardFunction>()) {
    return declare(*standardFunction);
  }

  llvm_unreachable("Unknown class type");
}

bool ClassLowerer::declareVariables(const ast::bmodelica::Class &cls) {
  if (auto model = cls.dyn_cast<ast::bmodelica::Model>()) {
    return declareVariables(*model);
  }

  if (auto package = cls.dyn_cast<ast::bmodelica::Package>()) {
    return declareVariables(*package);
  }

  if (auto function = cls.dyn_cast<ast::bmodelica::PartialDerFunction>()) {
    return declareVariables(*function);
  }

  if (auto record = cls.dyn_cast<ast::bmodelica::Record>()) {
    return declareVariables(*record);
  }

  if (auto standardFunction =
          cls.dyn_cast<ast::bmodelica::StandardFunction>()) {
    return declareVariables(*standardFunction);
  }

  llvm_unreachable("Unknown class type");
  return false;
}

bool ClassLowerer::declare(const ast::bmodelica::Member &variable) {
  mlir::Location location = loc(variable.getLocation());

  // The symbol table can't be built once it has duplicate names, thus it has
  // to be checked before creating the variable.
  mlir::SymbolTable &symbolTable = getSymbolTables().getSymbolTable(
      builder().getInsertionBlock()->getParentOp());

  if (symbolTable.lookup(variable.getName())) {
    mlir::emitError(location)
        << "'" << variable.getName() << "' is already declared in this scope";

    return false;
  }

  std::optional<VariableType> variableType =
      getVariableType(*variable.getType(), *variable.getTypePrefix());

  if (!variableType) {
    return false;
  }

  llvm::SmallVector<DimensionConstraint> dimensionConstraints;

  if (auto shapedType =
          mlir::dyn_cast<mlir::ShapedType>(variableType->unwrap())) {
    for (size_t dim = 0, rank = variable.getType()->getRank(); dim < rank;
         ++dim) {
      const ast::bmodelica::ArrayDimension *dimension =
          (*variable.getType())[dim];

      if (dimension->isDynamic()) {
        dimensionConstraints.push_back(dimension->hasExpression()
                                           ? DimensionConstraint::Fixed
                                           : DimensionConstraint::Free);
      }
    }
  }

  auto variableOp = builder().create<VariableOp>(
      location, variable.getName(), *variableType, dimensionConstraints);

  symbolTable.insert(variableOp);

  return true;
}

bool ClassLowerer::lower(const ast::bmodelica::Class &cls) {
  if (auto model = cls.dyn_cast<ast::bmodelica::Model>()) {
    return lower(*model);
  }

  if (auto package = cls.dyn_cast<ast::bmodelica::Package>()) {
    return lower(*package);
  }

  if (auto function = cls.dyn_cast<ast::bmodelica::PartialDerFunction>()) {
    return lower(*function);
  }

  if (auto record = cls.dyn_cast<ast::bmodelica::Record>()) {
    return lower(*record);
  }

  if (auto standardFunction =
          cls.dyn_cast<ast::bmodelica::StandardFunction>()) {
    return lower(*standardFunction);
  }

  llvm_unreachable("Unknown class type");
}

std::optional<VariableType>
ClassLowerer::getVariableType(const ast::bmodelica::VariableType &variableType,
                              const ast::bmodelica::TypePrefix &typePrefix) {
  llvm::SmallVector<int64_t, 3> shape;

  for (size_t i = 0, rank = variableType.getRank(); i < rank; ++i) {
    const ast::bmodelica::ArrayDimension *dimension = variableType[i];

    if (dimension->isDynamic()) {
      shape.push_back(VariableType::kDynamic);
    } else {
      shape.push_back(dimension->getNumericSize());
    }
  }

  mlir::Type baseType;

  if (auto builtInType = variableType.dyn_cast<ast::bmodelica::BuiltInType>()) {
    if (builtInType->getBuiltInTypeKind() ==
        ast::bmodelica::BuiltInType::Kind::Boolean) {
      baseType = BooleanType::get(builder().getContext());
    } else if (builtInType->getBuiltInTypeKind() ==
               ast::bmodelica::BuiltInType::Kind::Integer) {
      baseType = IntegerType::get(builder().getContext());
    } else if (builtInType->getBuiltInTypeKind() ==
               ast::bmodelica::BuiltInType::Kind::Real) {
      baseType = RealType::get(builder().getContext());
    } else {
      mlir::emitError(loc(variableType.getLocation()))
          << "String variables are not supported";

      return std::nullopt;
    }
  } else if (auto userDefinedType =
                 variableType.dyn_cast<ast::bmodelica::UserDefinedType>()) {
    auto symbolOp = resolveType(*userDefinedType, getLookupScope());

    if (!symbolOp) {
      return std::nullopt;
    }

    if (mlir::isa<RecordOp>(*symbolOp)) {
      baseType = RecordType::get(builder().getContext(),
                                 getSymbolRefFromRoot(*symbolOp));
    } else {
      mlir::emitError(loc(variableType.getLocation()))
          << "'"
          << userDefinedType->getElement(userDefinedType->getPathLength() - 1)
          << "' can't be the type of a variable, as it's not a record";

      return std::nullopt;
    }
  } else {
    llvm_unreachable("Unknown variable type");
    return nullptr;
  }

  VariabilityProperty variabilityProperty = VariabilityProperty::none;
  IOProperty ioProperty = IOProperty::none;

  if (typePrefix.isDiscrete()) {
    variabilityProperty = VariabilityProperty::discrete;
  } else if (typePrefix.isParameter()) {
    variabilityProperty = VariabilityProperty::parameter;
  } else if (typePrefix.isConstant()) {
    variabilityProperty = VariabilityProperty::constant;
  }

  if (typePrefix.isInput()) {
    ioProperty = IOProperty::input;
  } else if (typePrefix.isOutput()) {
    ioProperty = IOProperty::output;
  }

  return VariableType::get(shape, baseType, variabilityProperty, ioProperty);
}

bool ClassLowerer::lowerClassBody(const ast::bmodelica::Class &cls) {
  // Lower the constraints for the dynamic dimensions of the variables.
  for (const auto &variable : cls.getVariables()) {
    if (!lowerVariableDimensionConstraints(
            getSymbolTables().getSymbolTable(getClass(cls)),
            *variable->cast<ast::bmodelica::Member>())) {
      return false;
    }
  }

  // Create the equations.
  for (const auto &section : cls.getEquationSections()) {
    if (!lower(*section->cast<ast::bmodelica::EquationSection>())) {
      return false;
    }
  }

  return true;
}

bool ClassLowerer::createBindingEquation(
    const ast::bmodelica::Member &variable,
    const ast::bmodelica::Expression &expression) {
  mlir::Location location = loc(expression.getLocation());

  auto bindingEquationOp =
      builder().create<BindingEquationOp>(location, variable.getName());

  mlir::OpBuilder::InsertionGuard guard(builder());

  assert(bindingEquationOp.getBodyRegion().empty());

  mlir::Block *bodyBlock =
      builder().createBlock(&bindingEquationOp.getBodyRegion());

  builder().setInsertionPointToStart(bodyBlock);

  // Lower the expression and yield its value.
  auto expressionValue = lowerSingleValue(expression);
  if (!expressionValue) {
    return false;
  }

  builder().create<YieldOp>(location, *expressionValue);

  return true;
}

bool ClassLowerer::lowerStartAttribute(
    mlir::SymbolRefAttr variable, const ast::bmodelica::Expression &expression,
    bool fixed, bool each) {
  mlir::Location location = loc(expression.getLocation());

  auto startOp = builder().create<StartOp>(location, variable, fixed, each);

  mlir::OpBuilder::InsertionGuard guard(builder());

  assert(startOp.getBodyRegion().empty());
  mlir::Block *bodyBlock = builder().createBlock(&startOp.getBodyRegion());
  builder().setInsertionPointToStart(bodyBlock);

  auto value = lowerSingleValue(expression);
  if (!value) {
    return false;
  }

  builder().create<YieldOp>(location, *value);

  return true;
}

bool ClassLowerer::lowerVariableDimensionConstraints(
    mlir::SymbolTable &symbolTable, const ast::bmodelica::Member &variable) {
  mlir::Location location = loc(variable.getLocation());
  auto variableOp = symbolTable.lookup<VariableOp>(variable.getName());
  assert(variableOp != nullptr);

  if (variableOp.getNumOfFixedDimensions() != 0) {
    mlir::OpBuilder::InsertionGuard guard(builder());

    builder().setInsertionPointToStart(
        &variableOp.getConstraintsRegion().emplaceBlock());

    llvm::SmallVector<mlir::Value> fixedDimensions;

    for (size_t dim = 0, rank = variable.getType()->getRank(); dim < rank;
         ++dim) {
      const ast::bmodelica::ArrayDimension *dimension =
          (*variable.getType())[dim];

      if (dimension->hasExpression()) {
        const ast::bmodelica::Expression *sizeExpression =
            dimension->getExpression();
        auto loweredExpression = lowerSingleValue(*sizeExpression);
        if (!loweredExpression) {
          return false;
        }
        mlir::Value size = *loweredExpression;

        if (!mlir::isa<mlir::IndexType>(size.getType())) {
          size = builder().create<CastOp>(location, builder().getIndexType(),
                                          size);
        }

        fixedDimensions.push_back(size);
      }
    }

    builder().create<YieldOp>(location, fixedDimensions);
  }

  return true;
}
} // namespace marco::codegen::lowering::bmodelica
