#ifndef MARCO_IMPORT_BASEMODELICA_IFSTATEMENTLOWERER_H
#define MARCO_IMPORT_BASEMODELICA_IFSTATEMENTLOWERER_H

#include "marco/AST/BaseModelica/AST.h"
#include "marco/Import/BaseModelica/BridgeInterface.h"
#include "marco/Import/BaseModelica/Lowerer.h"

namespace marco::import::bmodelica {
class IfStatementLowerer : public Lowerer {
public:
  explicit IfStatementLowerer(BridgeInterface *bridge);

  [[nodiscard]] bool
  lower(const ast::bmodelica::IfStatement &statement) override;

protected:
  using Lowerer::lower;

private:
  std::optional<mlir::Value>
  lowerCondition(const ast::bmodelica::Expression &expression);

  [[nodiscard]] bool
  lower(const ast::bmodelica::StatementsBlock &statementsBlock);
};
} // namespace marco::import::bmodelica

#endif // MARCO_IMPORT_BASEMODELICA_IFSTATEMENTLOWERER_H
