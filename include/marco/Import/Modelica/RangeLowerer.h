#ifndef MARCO_IMPORT_MODELICA_RANGELOWERER_H
#define MARCO_IMPORT_MODELICA_RANGELOWERER_H

#include "marco/AST/Modelica/AST.h"
#include "marco/Import/Modelica/BridgeInterface.h"
#include "marco/Import/Modelica/Lowerer.h"

namespace marco::import::modelica {
class RangeLowerer : public Lowerer {
public:
  explicit RangeLowerer(BridgeInterface *bridge);

  [[nodiscard]] mlir::FailureOr<mlir::Value>
  lower(const ast::modelica::Range &range) override;

protected:
  using Lowerer::lower;
};
} // namespace marco::import::modelica

#endif // MARCO_IMPORT_MODELICA_RANGELOWERER_H
