#ifndef MARCO_IMPORT_MODELICA_ELEMENTMODIFICATIONLOWERER_H
#define MARCO_IMPORT_MODELICA_ELEMENTMODIFICATIONLOWERER_H

#include "marco/AST/Modelica/AST.h"
#include "marco/Import/Modelica/BridgeInterface.h"
#include "marco/Import/Modelica/Lowerer.h"

namespace marco::import::modelica {
class ElementModificationLowerer : public Lowerer {
public:
  explicit ElementModificationLowerer(BridgeInterface *bridge);

  [[nodiscard]] mlir::LogicalResult
  lower(const ast::modelica::ElementModification &modification) override;

protected:
  using Lowerer::lower;
};
} // namespace marco::import::modelica

#endif // MARCO_IMPORT_MODELICA_ELEMENTMODIFICATIONLOWERER_H
