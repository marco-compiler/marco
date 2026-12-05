#ifndef MARCO_IMPORT_MODELICA_STATEMENTLOWERER_H
#define MARCO_IMPORT_MODELICA_STATEMENTLOWERER_H

#include "marco/AST/Modelica/AST.h"
#include "marco/Import/Modelica/BridgeInterface.h"
#include "marco/Import/Modelica/Lowerer.h"

namespace marco::import::modelica {
class StatementLowerer : public Lowerer {
public:
  explicit StatementLowerer(BridgeInterface *bridge);

  [[nodiscard]] mlir::LogicalResult
  lower(const ast::modelica::Statement &statement) override;

protected:
  using Lowerer::lower;
};
} // namespace marco::import::modelica

#endif // MARCO_IMPORT_MODELICA_STATEMENTLOWERER_H
