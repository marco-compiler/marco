#ifndef MARCO_CODEGEN_LOWERING_MODELICA_MODIFICATIONLOWERER_H
#define MARCO_CODEGEN_LOWERING_MODELICA_MODIFICATIONLOWERER_H

#include "marco/AST/Modelica/AST.h"
#include "marco/Codegen/Lowering/Modelica/BridgeInterface.h"
#include "marco/Codegen/Lowering/Modelica/Lowerer.h"

namespace marco::codegen::lowering::modelica {
class ModificationLowerer : public Lowerer {
public:
  explicit ModificationLowerer(BridgeInterface *bridge);

  [[nodiscard]] mlir::LogicalResult
  lowerClassModification(const ast::modelica::ClassModification &modification,
                         mlir::Region &region) override;

  [[nodiscard]] mlir::LogicalResult
  lowerModification(const ast::modelica::Modification &modification,
                    mlir::Region &region) override;

  [[nodiscard]] mlir::LogicalResult
  lower(const ast::modelica::Argument &argument) override;

protected:
  using Lowerer::lower;

private:
  /// Get the block of a region, creating it if needed, and set the insertion
  /// point to its end.
  void setInsertionPointToRegionEnd(mlir::Region &region);
};
} // namespace marco::codegen::lowering::modelica

#endif // MARCO_CODEGEN_LOWERING_MODELICA_MODIFICATIONLOWERER_H
