#ifndef MARCO_IMPORT_MODELICA_ALGORITHMSECTIONLOWERER_H
#define MARCO_IMPORT_MODELICA_ALGORITHMSECTIONLOWERER_H

#include "marco/AST/Modelica/AST.h"
#include "marco/Import/Modelica/BridgeInterface.h"
#include "marco/Import/Modelica/Lowerer.h"

namespace marco::import::modelica {
class AlgorithmSectionLowerer : public Lowerer {
public:
  explicit AlgorithmSectionLowerer(BridgeInterface *bridge);

  [[nodiscard]] mlir::LogicalResult
  lower(const ast::modelica::AlgorithmSection &section) override;

protected:
  using Lowerer::lower;
};
} // namespace marco::import::modelica

#endif // MARCO_IMPORT_MODELICA_ALGORITHMSECTIONLOWERER_H
