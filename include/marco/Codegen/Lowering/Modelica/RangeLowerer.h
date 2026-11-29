#ifndef MARCO_CODEGEN_LOWERING_MODELICA_RANGELOWERER_H
#define MARCO_CODEGEN_LOWERING_MODELICA_RANGELOWERER_H

#include "marco/AST/Modelica/AST.h"
#include "marco/Codegen/Lowering/Modelica/BridgeInterface.h"
#include "marco/Codegen/Lowering/Modelica/Lowerer.h"

namespace marco::codegen::lowering::modelica {
class RangeLowerer : public Lowerer {
public:
  explicit RangeLowerer(BridgeInterface *bridge);

  [[nodiscard]] mlir::FailureOr<mlir::Value>
  lower(const ast::modelica::Range &range) override;

protected:
  using Lowerer::lower;
};
} // namespace marco::codegen::lowering::modelica

#endif // MARCO_CODEGEN_LOWERING_MODELICA_RANGELOWERER_H
