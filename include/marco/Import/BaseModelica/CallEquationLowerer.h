#ifndef MARCO_IMPORT_BASEMODELICA_CALLEQUATIONLOWERER_H
#define MARCO_IMPORT_BASEMODELICA_CALLEQUATIONLOWERER_H

#include "marco/AST/BaseModelica/AST.h"
#include "marco/Import/BaseModelica/BridgeInterface.h"
#include "marco/Import/BaseModelica/Lowerer.h"

namespace marco::import::bmodelica {
class CallEquationLowerer : public Lowerer {
public:
  explicit CallEquationLowerer(BridgeInterface *bridge);

  [[nodiscard]] virtual bool
  lower(const ast::bmodelica::CallEquation &equation) override;

protected:
  using Lowerer::lower;
};
} // namespace marco::import::bmodelica

#endif // MARCO_IMPORT_BASEMODELICA_CALLEQUATIONLOWERER_H
