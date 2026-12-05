#ifndef MARCO_IMPORT_BASEMODELICA_TUPLELOWERER_H
#define MARCO_IMPORT_BASEMODELICA_TUPLELOWERER_H

#include "marco/AST/BaseModelica/AST.h"
#include "marco/Import/BaseModelica/BridgeInterface.h"
#include "marco/Import/BaseModelica/Lowerer.h"

namespace marco::import::bmodelica {
class TupleLowerer : public Lowerer {
public:
  explicit TupleLowerer(BridgeInterface *bridge);

  std::optional<Results> lower(const ast::bmodelica::Tuple &tuple) override;

protected:
  using Lowerer::lower;
};
} // namespace marco::import::bmodelica

#endif // MARCO_IMPORT_BASEMODELICA_TUPLELOWERER_H
