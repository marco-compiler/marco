#ifndef MARCO_IMPORT_BASEMODELICA_FOREQUATIONLOWERER_H
#define MARCO_IMPORT_BASEMODELICA_FOREQUATIONLOWERER_H

#include "marco/AST/BaseModelica/AST.h"
#include "marco/Import/BaseModelica/BridgeInterface.h"
#include "marco/Import/BaseModelica/Lowerer.h"

namespace marco::import::bmodelica {
class ForEquationLowerer : public Lowerer {
public:
  explicit ForEquationLowerer(BridgeInterface *bridge);

  [[nodiscard]] bool
  lower(const ast::bmodelica::ForEquation &equation) override;

protected:
  using Lowerer::lower;
};
} // namespace marco::import::bmodelica

#endif // MARCO_IMPORT_BASEMODELICA_FOREQUATIONLOWERER_H
