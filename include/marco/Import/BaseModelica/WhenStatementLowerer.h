#ifndef MARCO_IMPORT_BASEMODELICA_WHENSTATEMENTLOWERER_H
#define MARCO_IMPORT_BASEMODELICA_WHENSTATEMENTLOWERER_H

#include "marco/AST/BaseModelica/AST.h"
#include "marco/Import/BaseModelica/BridgeInterface.h"
#include "marco/Import/BaseModelica/Lowerer.h"

namespace marco::import::bmodelica {
class WhenStatementLowerer : public Lowerer {
public:
  explicit WhenStatementLowerer(BridgeInterface *bridge);

  [[nodiscard]] bool
  lower(const ast::bmodelica::WhenStatement &statement) override;

protected:
  using Lowerer::lower;
};
} // namespace marco::import::bmodelica

#endif // MARCO_IMPORT_BASEMODELICA_WHENSTATEMENTLOWERER_H
