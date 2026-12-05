#ifndef MARCO_IMPORT_BASEMODELICA_EQUALITYEQUATIONLOWERER_H
#define MARCO_IMPORT_BASEMODELICA_EQUALITYEQUATIONLOWERER_H

#include "marco/AST/BaseModelica/AST.h"
#include "marco/Import/BaseModelica/BridgeInterface.h"
#include "marco/Import/BaseModelica/Lowerer.h"

namespace marco::import::bmodelica {
class EqualityEquationLowerer : public Lowerer {
public:
  explicit EqualityEquationLowerer(BridgeInterface *bridge);

  [[nodiscard]] bool
  lower(const ast::bmodelica::EqualityEquation &equation) override;

protected:
  using Lowerer::lower;
};
} // namespace marco::import::bmodelica

#endif // MARCO_IMPORT_BASEMODELICA_EQUALITYEQUATIONLOWERER_H
