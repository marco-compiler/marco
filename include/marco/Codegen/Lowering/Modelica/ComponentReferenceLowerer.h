#ifndef MARCO_CODEGEN_LOWERING_MODELICA_COMPONENTREFERENCELOWERER_H
#define MARCO_CODEGEN_LOWERING_MODELICA_COMPONENTREFERENCELOWERER_H

#include "marco/AST/Modelica/AST.h"
#include "marco/Codegen/Lowering/Modelica/BridgeInterface.h"
#include "marco/Codegen/Lowering/Modelica/Lowerer.h"

namespace marco::codegen::lowering::modelica {
class ComponentReferenceLowerer : public Lowerer {
public:
  explicit ComponentReferenceLowerer(BridgeInterface *bridge);

  [[nodiscard]] mlir::FailureOr<mlir::Value>
  lower(const ast::modelica::ComponentReference &reference) override;

protected:
  using Lowerer::lower;

private:
  /// Lower a reference to a class used as a value, which is allowed only for
  /// the Boolean and enumeration types: the result is the vector of all their
  /// values in order, as for the range of `for e in Colors loop`, that is
  /// {false, true} or {Colors.red, Colors.green, ...}. Other classes are
  /// reported as not being values.
  mlir::FailureOr<mlir::Value> lowerTypeAsRange(ClassNode *classNode,
                                                mlir::Location location);
};
} // namespace marco::codegen::lowering::modelica

#endif // MARCO_CODEGEN_LOWERING_MODELICA_COMPONENTREFERENCELOWERER_H
