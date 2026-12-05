#ifndef MARCO_IMPORT_MODELICA_EXTERNALCLAUSELOWERER_H
#define MARCO_IMPORT_MODELICA_EXTERNALCLAUSELOWERER_H

#include "marco/AST/Modelica/AST.h"
#include "marco/Import/Modelica/BridgeInterface.h"
#include "marco/Import/Modelica/Lowerer.h"

namespace marco::import::modelica {
class ExternalClauseLowerer : public Lowerer {
public:
  explicit ExternalClauseLowerer(BridgeInterface *bridge);

  [[nodiscard]] mlir::LogicalResult
  lower(const ast::modelica::ExternalClause &clause) override;

protected:
  using Lowerer::lower;
};
} // namespace marco::import::modelica

#endif // MARCO_IMPORT_MODELICA_EXTERNALCLAUSELOWERER_H
