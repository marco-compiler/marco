#ifndef MARCO_IMPORT_BASEMODELICA_SUBSCRIPTLOWERER_H
#define MARCO_IMPORT_BASEMODELICA_SUBSCRIPTLOWERER_H

#include "marco/AST/BaseModelica/AST.h"
#include "marco/Import/BaseModelica/BridgeInterface.h"
#include "marco/Import/BaseModelica/Lowerer.h"

namespace marco::import::bmodelica {
class SubscriptLowerer : public Lowerer {
public:
  explicit SubscriptLowerer(BridgeInterface *bridge);

  std::optional<Results>
  lower(const ast::bmodelica::Subscript &subscript) override;

protected:
  using Lowerer::lower;
};
} // namespace marco::import::bmodelica

#endif // MARCO_IMPORT_BASEMODELICA_SUBSCRIPTLOWERER_H
