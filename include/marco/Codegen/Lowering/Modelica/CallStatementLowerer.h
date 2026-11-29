#ifndef MARCO_CODEGEN_LOWERING_MODELICA_CALLSTATEMENTLOWERER_H
#define MARCO_CODEGEN_LOWERING_MODELICA_CALLSTATEMENTLOWERER_H

#include "marco/AST/Modelica/AST.h"
#include "marco/Codegen/Lowering/Modelica/BridgeInterface.h"
#include "marco/Codegen/Lowering/Modelica/Lowerer.h"

namespace marco::codegen::lowering::modelica {
class CallStatementLowerer : public Lowerer {
public:
  explicit CallStatementLowerer(BridgeInterface *bridge);

  [[nodiscard]] mlir::LogicalResult
  lower(const ast::modelica::CallStatement &statement) override;

protected:
  using Lowerer::lower;

private:
  /// Built-in operators with function syntax that are used as statements.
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
} // namespace marco::codegen::lowering::modelica

#endif // MARCO_CODEGEN_LOWERING_MODELICA_CALLSTATEMENTLOWERER_H
