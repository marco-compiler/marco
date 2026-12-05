#ifndef MARCO_IMPORT_BASEMODELICA_RECORDLOWERER_H
#define MARCO_IMPORT_BASEMODELICA_RECORDLOWERER_H

#include "marco/AST/BaseModelica/AST.h"
#include "marco/Import/BaseModelica/BridgeInterface.h"
#include "marco/Import/BaseModelica/Lowerer.h"

namespace marco::import::bmodelica {
class RecordLowerer : public Lowerer {
public:
  explicit RecordLowerer(BridgeInterface *bridge);

  void declare(const ast::bmodelica::Record &record) override;

  [[nodiscard]] bool
  declareVariables(const ast::bmodelica::Record &record) override;

  [[nodiscard]] bool lower(const ast::bmodelica::Record &record) override;

protected:
  using Lowerer::declare;
  using Lowerer::declareVariables;
  using Lowerer::lower;
};
} // namespace marco::import::bmodelica

#endif // MARCO_IMPORT_BASEMODELICA_RECORDLOWERER_H
