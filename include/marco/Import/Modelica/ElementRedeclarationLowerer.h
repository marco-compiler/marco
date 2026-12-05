#ifndef MARCO_IMPORT_MODELICA_ELEMENTREDECLARATIONLOWERER_H
#define MARCO_IMPORT_MODELICA_ELEMENTREDECLARATIONLOWERER_H

#include "marco/AST/Modelica/AST.h"
#include "marco/Import/Modelica/BridgeInterface.h"
#include "marco/Import/Modelica/Lowerer.h"

namespace marco::import::modelica {
class ElementRedeclarationLowerer : public Lowerer {
public:
  explicit ElementRedeclarationLowerer(BridgeInterface *bridge);

  [[nodiscard]] mlir::LogicalResult
  lower(const ast::modelica::ElementRedeclaration &redeclaration) override;

protected:
  using Lowerer::lower;
};
} // namespace marco::import::modelica

#endif // MARCO_IMPORT_MODELICA_ELEMENTREDECLARATIONLOWERER_H
