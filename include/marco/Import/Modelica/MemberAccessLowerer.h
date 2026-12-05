#ifndef MARCO_IMPORT_MODELICA_MEMBERACCESSLOWERER_H
#define MARCO_IMPORT_MODELICA_MEMBERACCESSLOWERER_H

#include "marco/AST/Modelica/AST.h"
#include "marco/Import/Modelica/BridgeInterface.h"
#include "marco/Import/Modelica/Lowerer.h"

namespace marco::import::modelica {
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
} // namespace marco::import::modelica

#endif // MARCO_IMPORT_MODELICA_MEMBERACCESSLOWERER_H
