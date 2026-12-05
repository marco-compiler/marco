#ifndef MARCO_IMPORT_MODELICA_WHILESTATEMENTLOWERER_H
#define MARCO_IMPORT_MODELICA_WHILESTATEMENTLOWERER_H

#include "marco/AST/Modelica/AST.h"
#include "marco/Import/Modelica/BridgeInterface.h"
#include "marco/Import/Modelica/Lowerer.h"

namespace marco::import::modelica {
class WhileStatementLowerer : public Lowerer {
public:
  explicit WhileStatementLowerer(BridgeInterface *bridge);

  [[nodiscard]] mlir::LogicalResult
  lower(const ast::modelica::WhileStatement &statement) override;

protected:
  using Lowerer::lower;
};
} // namespace marco::import::modelica

#endif // MARCO_IMPORT_MODELICA_WHILESTATEMENTLOWERER_H
