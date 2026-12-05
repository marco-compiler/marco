#ifndef MARCO_IMPORT_MODELICA_INHERITANCEMODIFICATIONLOWERER_H
#define MARCO_IMPORT_MODELICA_INHERITANCEMODIFICATIONLOWERER_H

#include "marco/AST/Modelica/AST.h"
#include "marco/Import/Modelica/BridgeInterface.h"
#include "marco/Import/Modelica/Lowerer.h"

namespace marco::import::modelica {
class InheritanceModificationLowerer : public Lowerer {
public:
  explicit InheritanceModificationLowerer(BridgeInterface *bridge);

  [[nodiscard]] mlir::LogicalResult
  lower(const ast::modelica::InheritanceModification &modification) override;

protected:
  using Lowerer::lower;
};
} // namespace marco::import::modelica

#endif // MARCO_IMPORT_MODELICA_INHERITANCEMODIFICATIONLOWERER_H
