#ifndef MARCO_CODEGEN_LOWERING_MODELICA_EQUATIONSECTIONLOWERER_H
#define MARCO_CODEGEN_LOWERING_MODELICA_EQUATIONSECTIONLOWERER_H

#include "marco/AST/Modelica/AST.h"
#include "marco/Codegen/Lowering/Modelica/BridgeInterface.h"
#include "marco/Codegen/Lowering/Modelica/Lowerer.h"

namespace marco::codegen::lowering::modelica {
class EquationSectionLowerer : public Lowerer {
public:
  explicit EquationSectionLowerer(BridgeInterface *bridge);

  [[nodiscard]] mlir::LogicalResult
  lower(const ast::modelica::EquationSection &section) override;

protected:
  using Lowerer::lower;
};
} // namespace marco::codegen::lowering::modelica

#endif // MARCO_CODEGEN_LOWERING_MODELICA_EQUATIONSECTIONLOWERER_H
