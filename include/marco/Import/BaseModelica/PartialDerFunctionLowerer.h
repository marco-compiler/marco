#ifndef MARCO_IMPORT_BASEMODELICA_PARTIALDERFUNCTIONLOWERER_H
#define MARCO_IMPORT_BASEMODELICA_PARTIALDERFUNCTIONLOWERER_H

#include "marco/AST/BaseModelica/AST.h"
#include "marco/Import/BaseModelica/BridgeInterface.h"
#include "marco/Import/BaseModelica/Lowerer.h"

namespace marco::import::bmodelica {
class PartialDerFunctionLowerer : public Lowerer {
public:
  explicit PartialDerFunctionLowerer(BridgeInterface *bridge);

  void declare(const ast::bmodelica::PartialDerFunction &function) override;

  [[nodiscard]] bool
  declareVariables(const ast::bmodelica::PartialDerFunction &function) override;

  [[nodiscard]] bool
  lower(const ast::bmodelica::PartialDerFunction &function) override;

protected:
  using Lowerer::declare;
  using Lowerer::declareVariables;
  using Lowerer::lower;
};
} // namespace marco::import::bmodelica

#endif // MARCO_IMPORT_BASEMODELICA_PARTIALDERFUNCTIONLOWERER_H
