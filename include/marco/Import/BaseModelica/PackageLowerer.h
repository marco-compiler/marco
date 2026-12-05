#ifndef MARCO_IMPORT_BASEMODELICA_PACKAGELOWERER_H
#define MARCO_IMPORT_BASEMODELICA_PACKAGELOWERER_H

#include "marco/AST/BaseModelica/AST.h"
#include "marco/Import/BaseModelica/BridgeInterface.h"
#include "marco/Import/BaseModelica/Lowerer.h"

namespace marco::import::bmodelica {
class PackageLowerer : public Lowerer {
public:
  explicit PackageLowerer(BridgeInterface *bridge);

  void declare(const ast::bmodelica::Package &package) override;

  [[nodiscard]] bool
  declareVariables(const ast::bmodelica::Package &package) override;

  [[nodiscard]] bool lower(const ast::bmodelica::Package &package) override;

protected:
  using Lowerer::declare;
  using Lowerer::declareVariables;
  using Lowerer::lower;
};
} // namespace marco::import::bmodelica

#endif // MARCO_IMPORT_BASEMODELICA_PACKAGELOWERER_H
