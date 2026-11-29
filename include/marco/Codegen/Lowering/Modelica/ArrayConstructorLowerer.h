#ifndef MARCO_CODEGEN_LOWERING_MODELICA_ARRAYCONSTRUCTORLOWERER_H
#define MARCO_CODEGEN_LOWERING_MODELICA_ARRAYCONSTRUCTORLOWERER_H

#include "marco/AST/Modelica/AST.h"
#include "marco/Codegen/Lowering/Modelica/BridgeInterface.h"
#include "marco/Codegen/Lowering/Modelica/Lowerer.h"

namespace marco::codegen::lowering::modelica {
class ArrayConstructorLowerer : public Lowerer {
public:
  explicit ArrayConstructorLowerer(BridgeInterface *bridge);

  [[nodiscard]] mlir::FailureOr<mlir::Value>
  lower(const ast::modelica::ArrayConstructor &constructor) override;

protected:
  using Lowerer::lower;
};
} // namespace marco::codegen::lowering::modelica

#endif // MARCO_CODEGEN_LOWERING_MODELICA_ARRAYCONSTRUCTORLOWERER_H
