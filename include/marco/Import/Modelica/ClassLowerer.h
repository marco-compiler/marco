#ifndef MARCO_IMPORT_MODELICA_CLASSLOWERER_H
#define MARCO_IMPORT_MODELICA_CLASSLOWERER_H

#include "marco/AST/Modelica/AST.h"
#include "marco/Import/Modelica/BridgeInterface.h"
#include "marco/Import/Modelica/Lowerer.h"

namespace marco::import::modelica {
class ClassLowerer : public Lowerer {
public:
  explicit ClassLowerer(BridgeInterface *bridge);

  void lowerClass(ClassNode *classNode) override;

  [[nodiscard]] mlir::LogicalResult lowerClassDefinition(
      const ast::modelica::ClassDefinition &definition, ClassNode *classNode,
      ClassNode *classScope, const ast::modelica::ElementPrefixes &prefixes,
      bool isEach,
      const ast::modelica::ConstrainingClause *constraint) override;

private:
  /// Verify the 'derivative' and 'inverse' annotations of a function.
  mlir::LogicalResult verifyFunctionAnnotation(mlir::DictionaryAttr annotation,
                                               ClassNode *classNode,
                                               mlir::Location location);

  /// Set the prefixes of the element declaration on an operation representing
  /// the definition of a class or of an enumeration.
  template <typename Op>
  void setElementPrefixes(Op op, const ast::modelica::ElementPrefixes &prefixes,
                          bool isEach);

  /// Lower the constraining clause of a replaceable class, if any.
  mlir::LogicalResult
  lowerConstrainingClause(const ast::modelica::ConstrainingClause *constraint);

  /// Create an operation of the given type, named as the class, and set the
  /// flags that all the class operations have: the prefixes of the element
  /// declaration (protected, redeclare, final, inner, outer, replaceable,
  /// each), 'encapsulated' and 'partial'.
  template <typename Op>
  Op createRestrictedClassOp(mlir::Location location,
                             const ast::modelica::ClassDefinition &definition,
                             const ast::modelica::ElementPrefixes &prefixes,
                             bool isEach);

  /// Create the operation representing the definition of a class, whose type
  /// depends on the restriction (model, record, function, ...). The flags
  /// specific to a restriction are set too: 'operator' for records and
  /// functions, 'expandable' for connectors, 'impure' for functions.
  mlir::modelica::ClassInterface
  createClassOp(mlir::Location location,
                const ast::modelica::ClassDefinition &definition,
                const ast::modelica::ElementPrefixes &prefixes, bool isEach);
};
} // namespace marco::import::modelica

#endif // MARCO_IMPORT_MODELICA_CLASSLOWERER_H
