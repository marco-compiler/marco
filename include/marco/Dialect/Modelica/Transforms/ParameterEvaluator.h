#ifndef MARCO_DIALECT_MODELICA_TRANSFORMS_PARAMETEREVALUATOR_H
#define MARCO_DIALECT_MODELICA_TRANSFORMS_PARAMETEREVALUATOR_H

#include "marco/Dialect/Modelica/IR/Dialect.h"
#include "mlir/IR/Attributes.h"
#include "mlir/IR/Block.h"
#include "mlir/IR/Value.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringMap.h"
#include "llvm/ADT/StringSet.h"
#include <optional>

namespace mlir::modelica {
/// Evaluator of the expressions of a class at compile time. The values of
/// the parameters and of the constants of the class are given by their
/// bindings, while the values of other SSA values, such as iterators, can be
/// set explicitly.
class ParameterEvaluator {
public:
  /// Create an evaluator for the variables declared within the given body of
  /// a class.
  explicit ParameterEvaluator(mlir::Block &classBody);

  /// Set the value of an SSA value, such as the value of an iterator.
  void setValue(mlir::Value value, mlir::Attribute attr);

  /// Remove the value previously set for an SSA value.
  void eraseValue(mlir::Value value);

  /// Get the value set for an SSA value, if any.
  mlir::Attribute getValue(mlir::Value value) const;

  /// Evaluate a value. Returns a null attribute if the value can't be
  /// evaluated.
  mlir::Attribute evaluate(mlir::Value value);

  /// Evaluate the elements of a vector.
  std::optional<llvm::SmallVector<mlir::Attribute>>
  evaluateVector(mlir::Value value);

  /// Evaluate the value yielded by a region with a single block.
  mlir::Attribute evaluateYield(mlir::Region &region);

private:
  /// Compute the value of the leaves of the expressions, that is the values
  /// that have been set and the references to parameters and constants.
  std::optional<mlir::Attribute> lookup(mlir::Value value);

private:
  /// The variables of the class, by name.
  llvm::StringMap<VariableOp> variables;

  /// The values set explicitly.
  llvm::DenseMap<mlir::Value, mlir::Attribute> values;

  /// The values of the parameters and of the constants computed so far.
  /// Null attributes are stored for the ones that can't be evaluated.
  llvm::StringMap<mlir::Attribute> parameterValues;

  /// The parameters and constants being evaluated, in order to detect the
  /// cyclic bindings.
  llvm::StringSet<> evaluatingParameters;
};
} // namespace mlir::modelica

#endif // MARCO_DIALECT_MODELICA_TRANSFORMS_PARAMETEREVALUATOR_H
