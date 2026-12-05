#ifndef MARCO_IMPORT_BASEMODELICA_EXPRESSIONLOWERER_H
#define MARCO_IMPORT_BASEMODELICA_EXPRESSIONLOWERER_H

#include "marco/AST/BaseModelica/AST.h"
#include "marco/Import/BaseModelica/BridgeInterface.h"
#include "marco/Import/BaseModelica/Lowerer.h"
#include "marco/Import/BaseModelica/Results.h"

namespace marco::import::bmodelica {
class ExpressionLowerer : public Lowerer {
public:
  explicit ExpressionLowerer(BridgeInterface *bridge);

  std::optional<Results>
  lower(const ast::bmodelica::Expression &expression) override;

protected:
  using Lowerer::lower;
};
} // namespace marco::import::bmodelica

#endif // MARCO_IMPORT_BASEMODELICA_EXPRESSIONLOWERER_H
