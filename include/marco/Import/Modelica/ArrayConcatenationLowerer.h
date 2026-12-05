#ifndef MARCO_IMPORT_MODELICA_ARRAYCONCATENATIONLOWERER_H
#define MARCO_IMPORT_MODELICA_ARRAYCONCATENATIONLOWERER_H

#include "marco/AST/Modelica/AST.h"
#include "marco/Import/Modelica/BridgeInterface.h"
#include "marco/Import/Modelica/Lowerer.h"

namespace marco::import::modelica {
class ArrayConcatenationLowerer : public Lowerer {
public:
  explicit ArrayConcatenationLowerer(BridgeInterface *bridge);

  [[nodiscard]] mlir::FailureOr<mlir::Value>
  lower(const ast::modelica::ArrayConcatenation &concatenation) override;

protected:
  using Lowerer::lower;
};
} // namespace marco::import::modelica

#endif // MARCO_IMPORT_MODELICA_ARRAYCONCATENATIONLOWERER_H
