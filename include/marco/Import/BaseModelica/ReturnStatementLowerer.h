#ifndef MARCO_IMPORT_BASEMODELICA_RETURNSTATEMENTLOWERER_H
#define MARCO_IMPORT_BASEMODELICA_RETURNSTATEMENTLOWERER_H

#include "marco/AST/BaseModelica/AST.h"
#include "marco/Import/BaseModelica/BridgeInterface.h"
#include "marco/Import/BaseModelica/Lowerer.h"

namespace marco::import::bmodelica {
class ReturnStatementLowerer : public Lowerer {
public:
  explicit ReturnStatementLowerer(BridgeInterface *bridge);

  [[nodiscard]] bool
  lower(const ast::bmodelica::ReturnStatement &statement) override;

protected:
  using Lowerer::lower;
};
} // namespace marco::import::bmodelica

#endif // MARCO_IMPORT_BASEMODELICA_RETURNSTATEMENTLOWERER_H
