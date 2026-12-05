#ifndef MARCO_IMPORT_BASEMODELICA_ASSIGNMENTSTATEMENTLOWERER_H
#define MARCO_IMPORT_BASEMODELICA_ASSIGNMENTSTATEMENTLOWERER_H

#include "marco/AST/BaseModelica/AST.h"
#include "marco/Import/BaseModelica/BridgeInterface.h"
#include "marco/Import/BaseModelica/Lowerer.h"

namespace marco::import::bmodelica {
class AssignmentStatementLowerer : public Lowerer {
public:
  explicit AssignmentStatementLowerer(BridgeInterface *bridge);

  [[nodiscard]] bool
  lower(const ast::bmodelica::AssignmentStatement &statement) override;

  [[nodiscard]] bool lowerAssignmentToComponentReference(
      mlir::Location assignmentLoc,
      const ast::bmodelica::ComponentReference &destination,
      mlir::Value value) override;

protected:
  using Lowerer::lower;
};
} // namespace marco::import::bmodelica

#endif // MARCO_IMPORT_BASEMODELICA_ASSIGNMENTSTATEMENTLOWERER_H
