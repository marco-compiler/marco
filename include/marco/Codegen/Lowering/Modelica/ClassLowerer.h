#ifndef MARCO_CODEGEN_LOWERING_MODELICA_CLASSLOWERER_H
#define MARCO_CODEGEN_LOWERING_MODELICA_CLASSLOWERER_H

#include "marco/AST/Modelica/AST.h"
#include "marco/Codegen/Lowering/Modelica/BridgeInterface.h"
#include "marco/Codegen/Lowering/Modelica/Lowerer.h"

namespace marco::codegen::lowering::modelica {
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
} // namespace marco::codegen::lowering::modelica

#endif // MARCO_CODEGEN_LOWERING_MODELICA_CLASSLOWERER_H
