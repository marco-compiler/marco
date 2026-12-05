#ifndef MARCO_IMPORT_BASEMODELICA_WHENEQUATIONLOWERER_H
#define MARCO_IMPORT_BASEMODELICA_WHENEQUATIONLOWERER_H

#include "marco/AST/BaseModelica/AST.h"
#include "marco/Import/BaseModelica/BridgeInterface.h"
#include "marco/Import/BaseModelica/Lowerer.h"

namespace marco::import::bmodelica {
class WhenEquationLowerer : public Lowerer {
public:
  explicit WhenEquationLowerer(BridgeInterface *bridge);

  [[nodiscard]] bool
  lower(const ast::bmodelica::WhenEquation &equation) override;

protected:
  using Lowerer::lower;
};
} // namespace marco::import::bmodelica

#endif // MARCO_IMPORT_BASEMODELICA_WHENEQUATIONLOWERER_H
