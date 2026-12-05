#ifndef MARCO_IMPORT_MODELICA_EXTENDSCLAUSELOWERER_H
#define MARCO_IMPORT_MODELICA_EXTENDSCLAUSELOWERER_H

#include "marco/AST/Modelica/AST.h"
#include "marco/Import/Modelica/BridgeInterface.h"
#include "marco/Import/Modelica/Lowerer.h"

namespace marco::import::modelica {
class ExtendsClauseLowerer : public Lowerer {
public:
  explicit ExtendsClauseLowerer(BridgeInterface *bridge);

  [[nodiscard]] mlir::LogicalResult
  lower(const ast::modelica::ExtendsClause &clause) override;

protected:
  using Lowerer::lower;
};
} // namespace marco::import::modelica

#endif // MARCO_IMPORT_MODELICA_EXTENDSCLAUSELOWERER_H
