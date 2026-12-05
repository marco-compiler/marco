#ifndef MARCO_IMPORT_MODELICA_CALLEQUATIONLOWERER_H
#define MARCO_IMPORT_MODELICA_CALLEQUATIONLOWERER_H

#include "marco/AST/Modelica/AST.h"
#include "marco/Import/Modelica/BridgeInterface.h"
#include "marco/Import/Modelica/Lowerer.h"

namespace marco::import::modelica {
class CallEquationLowerer : public Lowerer {
public:
  explicit CallEquationLowerer(BridgeInterface *bridge);

  [[nodiscard]] mlir::LogicalResult
  lower(const ast::modelica::CallEquation &equation) override;

protected:
  using Lowerer::lower;

private:
  /// Built-in operators with function syntax that are used as equations.
  enum class ProceduralBuiltin {
    None,
    Assert,
    Terminate,
    Reinit,
    ConnectionsBranch,
    ConnectionsRoot,
    ConnectionsPotentialRoot,
    ConnectionsUniqueRoot
  };

  /// Get the built-in operator called by a function call, if any. User
  /// definitions with the same name take precedence.
  ProceduralBuiltin getProceduralBuiltin(const ast::modelica::Call &call);

  /// Lower a call to a built-in procedural operator into the operation
  /// representing it.
  template <typename Op>
  mlir::LogicalResult
  lowerProcedural(const ast::modelica::Call &call,
                  llvm::ArrayRef<llvm::StringRef> parameters,
                  size_t minArguments);
};
} // namespace marco::import::modelica

#endif // MARCO_IMPORT_MODELICA_CALLEQUATIONLOWERER_H
