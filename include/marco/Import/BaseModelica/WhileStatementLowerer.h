#ifndef MARCO_IMPORT_BASEMODELICA_WHILESTATEMENTLOWERER_H
#define MARCO_IMPORT_BASEMODELICA_WHILESTATEMENTLOWERER_H

#include "marco/AST/BaseModelica/AST.h"
#include "marco/Import/BaseModelica/BridgeInterface.h"
#include "marco/Import/BaseModelica/Lowerer.h"

namespace marco::import::bmodelica {
class WhileStatementLowerer : public Lowerer {
public:
  explicit WhileStatementLowerer(BridgeInterface *bridge);

  [[nodiscard]] bool
  lower(const ast::bmodelica::WhileStatement &statement) override;

protected:
  using Lowerer::lower;
};
} // namespace marco::import::bmodelica

#endif // MARCO_IMPORT_BASEMODELICA_WHILESTATEMENTLOWERER_H
