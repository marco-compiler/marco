#ifndef MARCO_CODEGEN_LOWERING_MODELICA_MEMBERACCESSLOWERER_H
#define MARCO_CODEGEN_LOWERING_MODELICA_MEMBERACCESSLOWERER_H

#include "marco/AST/Modelica/AST.h"
#include "marco/Codegen/Lowering/Modelica/BridgeInterface.h"
#include "marco/Codegen/Lowering/Modelica/Lowerer.h"

namespace marco::codegen::lowering::modelica {
class MemberAccessLowerer : public Lowerer {
public:
  explicit MemberAccessLowerer(BridgeInterface *bridge);

  [[nodiscard]] mlir::FailureOr<mlir::Value>
  lower(const ast::modelica::MemberAccess &access) override;

  [[nodiscard]] mlir::FailureOr<mlir::Value>
  lowerMemberAccess(mlir::Value object, llvm::StringRef member,
                    mlir::Location location) override;

protected:
  using Lowerer::lower;
};
} // namespace marco::codegen::lowering::modelica

#endif // MARCO_CODEGEN_LOWERING_MODELICA_MEMBERACCESSLOWERER_H
