#ifndef MARCO_IMPORT_BASEMODELICA_STATEMENTLOWERER_H
#define MARCO_IMPORT_BASEMODELICA_STATEMENTLOWERER_H

#include "marco/AST/BaseModelica/AST.h"
#include "marco/Import/BaseModelica/BridgeInterface.h"
#include "marco/Import/BaseModelica/Lowerer.h"

namespace marco::import::bmodelica {
class StatementLowerer : public Lowerer {
public:
  explicit StatementLowerer(BridgeInterface *bridge);

  [[nodiscard]] bool lower(const ast::bmodelica::Statement &statement) override;

protected:
  using Lowerer::lower;
};
} // namespace marco::import::bmodelica

#endif // MARCO_IMPORT_BASEMODELICA_STATEMENTLOWERER_H
