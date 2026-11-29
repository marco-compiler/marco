#ifndef MARCO_CODEGEN_LOWERING_MODELICA_ENDLOWERER_H
#define MARCO_CODEGEN_LOWERING_MODELICA_ENDLOWERER_H

#include "marco/AST/Modelica/AST.h"
#include "marco/Codegen/Lowering/Modelica/BridgeInterface.h"
#include "marco/Codegen/Lowering/Modelica/Lowerer.h"

namespace marco::codegen::lowering::modelica {
class EndLowerer : public Lowerer {
public:
  explicit EndLowerer(BridgeInterface *bridge);

  [[nodiscard]] mlir::FailureOr<mlir::Value>
  lower(const ast::modelica::End &end) override;

protected:
  using Lowerer::lower;
};
} // namespace marco::codegen::lowering::modelica

#endif // MARCO_CODEGEN_LOWERING_MODELICA_ENDLOWERER_H
