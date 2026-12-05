#ifndef MARCO_IMPORT_MODELICA_ELEMENTLOWERER_H
#define MARCO_IMPORT_MODELICA_ELEMENTLOWERER_H

#include "marco/AST/Modelica/AST.h"
#include "marco/Import/Modelica/BridgeInterface.h"
#include "marco/Import/Modelica/Lowerer.h"

namespace marco::import::modelica {
class ElementLowerer : public Lowerer {
public:
  explicit ElementLowerer(BridgeInterface *bridge);

  [[nodiscard]] mlir::LogicalResult
  lowerElement(const ast::modelica::Node &element,
               ClassNode *classNode) override;
};
} // namespace marco::import::modelica

#endif // MARCO_IMPORT_MODELICA_ELEMENTLOWERER_H
