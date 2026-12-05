#ifndef MARCO_IMPORT_BASEMODELICA_CALLSTATEMENTLOWERER_H
#define MARCO_IMPORT_BASEMODELICA_CALLSTATEMENTLOWERER_H

#include "marco/AST/BaseModelica/AST.h"
#include "marco/Import/BaseModelica/BridgeInterface.h"
#include "marco/Import/BaseModelica/Lowerer.h"

namespace marco::import::bmodelica {
class CallStatementLowerer : public Lowerer {
public:
  explicit CallStatementLowerer(BridgeInterface *bridge);

  [[nodiscard]] bool
  lower(const ast::bmodelica::CallStatement &statement) override;

protected:
  using Lowerer::lower;
};
} // namespace marco::import::bmodelica

#endif // MARCO_IMPORT_BASEMODELICA_CALLSTATEMENTLOWERER_H
