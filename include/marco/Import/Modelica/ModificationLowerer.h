#ifndef MARCO_IMPORT_MODELICA_MODIFICATIONLOWERER_H
#define MARCO_IMPORT_MODELICA_MODIFICATIONLOWERER_H

#include "marco/AST/Modelica/AST.h"
#include "marco/Import/Modelica/BridgeInterface.h"
#include "marco/Import/Modelica/Lowerer.h"

namespace marco::import::modelica {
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
} // namespace marco::import::modelica

#endif // MARCO_IMPORT_MODELICA_MODIFICATIONLOWERER_H
