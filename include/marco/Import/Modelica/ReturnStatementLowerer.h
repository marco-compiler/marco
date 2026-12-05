#ifndef MARCO_IMPORT_MODELICA_RETURNSTATEMENTLOWERER_H
#define MARCO_IMPORT_MODELICA_RETURNSTATEMENTLOWERER_H

#include "marco/AST/Modelica/AST.h"
#include "marco/Import/Modelica/BridgeInterface.h"
#include "marco/Import/Modelica/Lowerer.h"

namespace marco::import::modelica {
class ReturnStatementLowerer : public Lowerer {
public:
  explicit ReturnStatementLowerer(BridgeInterface *bridge);

  [[nodiscard]] mlir::LogicalResult
  lower(const ast::modelica::ReturnStatement &statement) override;

protected:
  using Lowerer::lower;
};
} // namespace marco::import::modelica

#endif // MARCO_IMPORT_MODELICA_RETURNSTATEMENTLOWERER_H
