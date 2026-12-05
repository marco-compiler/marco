#ifndef MARCO_IMPORT_MODELICA_BREAKSTATEMENTLOWERER_H
#define MARCO_IMPORT_MODELICA_BREAKSTATEMENTLOWERER_H

#include "marco/AST/Modelica/AST.h"
#include "marco/Import/Modelica/BridgeInterface.h"
#include "marco/Import/Modelica/Lowerer.h"

namespace marco::import::modelica {
class BreakStatementLowerer : public Lowerer {
public:
  explicit BreakStatementLowerer(BridgeInterface *bridge);

  [[nodiscard]] mlir::LogicalResult
  lower(const ast::modelica::BreakStatement &statement) override;

protected:
  using Lowerer::lower;
};
} // namespace marco::import::modelica

#endif // MARCO_IMPORT_MODELICA_BREAKSTATEMENTLOWERER_H
