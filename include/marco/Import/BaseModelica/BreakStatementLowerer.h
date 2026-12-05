#ifndef MARCO_IMPORT_BASEMODELICA_BREAKSTATEMENTLOWERER_H
#define MARCO_IMPORT_BASEMODELICA_BREAKSTATEMENTLOWERER_H

#include "marco/AST/BaseModelica/AST.h"
#include "marco/Import/BaseModelica/BridgeInterface.h"
#include "marco/Import/BaseModelica/Lowerer.h"

namespace marco::import::bmodelica {
class BreakStatementLowerer : public Lowerer {
public:
  explicit BreakStatementLowerer(BridgeInterface *bridge);

  [[nodiscard]] bool
  lower(const ast::bmodelica::BreakStatement &statement) override;

protected:
  using Lowerer::lower;
};
} // namespace marco::import::bmodelica

#endif // MARCO_IMPORT_BASEMODELICA_BREAKSTATEMENTLOWERER_H
