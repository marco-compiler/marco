#include "marco/Dialect/Modelica/Transforms/ParameterEvaluator.h"
#include "marco/Dialect/Modelica/Transforms/ExpressionInterpreter.h"

using namespace ::mlir::modelica;

namespace mlir::modelica {
ParameterEvaluator::ParameterEvaluator(mlir::Block &classBody) {
  for (auto variableOp : classBody.getOps<VariableOp>()) {
    variables[variableOp.getSymName()] = variableOp;
  }
}

void ParameterEvaluator::setValue(mlir::Value value, mlir::Attribute attr) {
  values[value] = attr;
}

void ParameterEvaluator::eraseValue(mlir::Value value) { values.erase(value); }

mlir::Attribute ParameterEvaluator::getValue(mlir::Value value) const {
  return values.lookup(value);
}

mlir::Attribute ParameterEvaluator::evaluate(mlir::Value value) {
  ExpressionInterpreter interpreter(
      [this](mlir::Value value) { return lookup(value); });

  return interpreter.evaluate(value);
}

std::optional<llvm::SmallVector<mlir::Attribute>>
ParameterEvaluator::evaluateVector(mlir::Value value) {
  auto arrayAttr = mlir::dyn_cast_or_null<ArrayValueAttr>(evaluate(value));

  if (!arrayAttr || arrayAttr.getTensorType().getRank() != 1) {
    return std::nullopt;
  }

  return llvm::to_vector(arrayAttr.getElements());
}

mlir::Attribute ParameterEvaluator::evaluateYield(mlir::Region &region) {
  if (region.empty()) {
    return nullptr;
  }

  mlir::Operation *terminator = region.front().getTerminator();

  if (!terminator || terminator->getNumOperands() != 1) {
    return nullptr;
  }

  return evaluate(terminator->getOperand(0));
}

std::optional<mlir::Attribute> ParameterEvaluator::lookup(mlir::Value value) {
  if (auto it = values.find(value); it != values.end()) {
    return it->second;
  }

  auto refOp = value.getDefiningOp<RefOp>();

  if (!refOp || !refOp.hasSimpleName()) {
    return std::nullopt;
  }

  llvm::StringRef name = refOp.getSimpleName();

  if (auto it = parameterValues.find(name); it != parameterValues.end()) {
    return it->second;
  }

  // The values of parameters and constants are given by their bindings.
  VariableOp variableOp = variables.lookup(name);

  if (!variableOp || !variableOp.getVariability() ||
      *variableOp.getVariability() == Variability::discrete) {
    return mlir::Attribute();
  }

  mlir::Value binding = variableOp.getBinding();

  if (!binding ||
      variableOp.getModificationRegion().front().getNumArguments() != 0 ||
      !evaluatingParameters.insert(name).second) {
    return mlir::Attribute();
  }

  // The value of the binding may need the implicit conversion to the type of
  // the variable.
  mlir::Attribute result = evaluate(binding);

  if (result) {
    result = convertConstant(result, refOp.getResult().getType());
  }

  evaluatingParameters.erase(name);
  parameterValues[name] = result;
  return result;
}
} // namespace mlir::modelica
