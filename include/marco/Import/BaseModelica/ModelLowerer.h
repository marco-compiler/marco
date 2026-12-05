#ifndef MARCO_IMPORT_BASEMODELICA_MODELLOWERER_H
#define MARCO_IMPORT_BASEMODELICA_MODELLOWERER_H

#include "marco/AST/BaseModelica/AST.h"
#include "marco/Import/BaseModelica/BridgeInterface.h"
#include "marco/Import/BaseModelica/Lowerer.h"

namespace marco::import::bmodelica {
class ModelLowerer : public Lowerer {
public:
  explicit ModelLowerer(BridgeInterface *bridge);

  void declare(const ast::bmodelica::Model &model) override;

  [[nodiscard]] bool
  declareVariables(const ast::bmodelica::Model &model) override;

  [[nodiscard]] bool lower(const ast::bmodelica::Model &model) override;

  [[nodiscard]] bool
  lowerVariableAttributes(mlir::bmodelica::ModelOp modelOp,
                          const ast::bmodelica::Member &variable);

  [[nodiscard]] bool lowerVariableAttributes(
      mlir::bmodelica::ModelOp modelOp,
      llvm::SmallVectorImpl<mlir::bmodelica::VariableOp> &components,
      const ast::bmodelica::ClassModification &classModification);

  [[nodiscard]] bool
  lowerExperimentAnnotation(mlir::bmodelica::ModelOp modelOp,
                            const ast::bmodelica::Model &model);

protected:
  using Lowerer::declare;
  using Lowerer::declareVariables;
  using Lowerer::lower;
};
} // namespace marco::import::bmodelica

#endif // MARCO_IMPORT_BASEMODELICA_MODELLOWERER_H
