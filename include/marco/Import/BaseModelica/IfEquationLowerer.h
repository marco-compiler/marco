#ifndef MARCO_IMPORT_BASEMODELICA_IFEQUATIONLOWERER_H
#define MARCO_IMPORT_BASEMODELICA_IFEQUATIONLOWERER_H

#include "marco/AST/BaseModelica/AST.h"
#include "marco/Import/BaseModelica/BridgeInterface.h"
#include "marco/Import/BaseModelica/Lowerer.h"

namespace marco::import::bmodelica {
class IfEquationLowerer : public Lowerer {
public:
  explicit IfEquationLowerer(BridgeInterface *bridge);

  [[nodiscard]] virtual bool
  lower(const ast::bmodelica::IfEquation &equation) override;

protected:
  using Lowerer::lower;
};
} // namespace marco::import::bmodelica

#endif // MARCO_IMPORT_BASEMODELICA_IFEQUATIONLOWERER_H
