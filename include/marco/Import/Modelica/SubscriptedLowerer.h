#ifndef MARCO_IMPORT_MODELICA_SUBSCRIPTEDLOWERER_H
#define MARCO_IMPORT_MODELICA_SUBSCRIPTEDLOWERER_H

#include "marco/AST/Modelica/AST.h"
#include "marco/Import/Modelica/BridgeInterface.h"
#include "marco/Import/Modelica/Lowerer.h"

namespace marco::import::modelica {
class SubscriptedLowerer : public Lowerer {
public:
  explicit SubscriptedLowerer(BridgeInterface *bridge);

  [[nodiscard]] mlir::FailureOr<mlir::Value>
  lower(const ast::modelica::Subscripted &subscripted) override;

  [[nodiscard]] mlir::FailureOr<mlir::Value> lowerSubscripts(
      mlir::Value array,
      ast::modelica::ChildrenRef<ast::modelica::Expression> subscripts,
      mlir::Location location, size_t leadingDims = 0) override;

protected:
  using Lowerer::lower;
};
} // namespace marco::import::modelica

#endif // MARCO_IMPORT_MODELICA_SUBSCRIPTEDLOWERER_H
