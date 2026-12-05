#ifndef MARCO_IMPORT_MODELICA_IMPORTCLAUSELOWERER_H
#define MARCO_IMPORT_MODELICA_IMPORTCLAUSELOWERER_H

#include "marco/AST/Modelica/AST.h"
#include "marco/Import/Modelica/BridgeInterface.h"
#include "marco/Import/Modelica/Lowerer.h"

namespace marco::import::modelica {
class ImportClauseLowerer : public Lowerer {
public:
  explicit ImportClauseLowerer(BridgeInterface *bridge);

  [[nodiscard]] mlir::LogicalResult
  lower(const ast::modelica::ImportClause &clause) override;

protected:
  using Lowerer::lower;
};
} // namespace marco::import::modelica

#endif // MARCO_IMPORT_MODELICA_IMPORTCLAUSELOWERER_H
