#ifndef MARCO_CODEGEN_LOWERING_BASEMODELICA_STANDARDFUNCTIONLOWERER_H
#define MARCO_CODEGEN_LOWERING_BASEMODELICA_STANDARDFUNCTIONLOWERER_H

#include "marco/AST/BaseModelica/AST.h"
#include "marco/Codegen/Lowering/BaseModelica/BridgeInterface.h"
#include "marco/Codegen/Lowering/BaseModelica/Lowerer.h"

namespace marco::codegen::lowering::bmodelica {
class StandardFunctionLowerer : public Lowerer {
public:
  explicit StandardFunctionLowerer(BridgeInterface *bridge);

  void declare(const ast::bmodelica::StandardFunction &function) override;

  [[nodiscard]] bool
  declareVariables(const ast::bmodelica::StandardFunction &function) override;

  [[nodiscard]] bool
  lower(const ast::bmodelica::StandardFunction &function) override;

protected:
  using Lowerer::declare;
  using Lowerer::declareVariables;
  using Lowerer::lower;

private:
  [[nodiscard]] bool
  lowerVariableDefaultValue(const ast::bmodelica::Member &variable);

  bool isRecordConstructor(const ast::bmodelica::StandardFunction &function);

  /// Check the annotations of a function, whose accessors require them to be
  /// well formed. The names are the ones of the inputs and outputs.
  [[nodiscard]] bool
  validateAnnotation(const ast::bmodelica::Annotation &annotation,
                     const llvm::StringSet<> &names);

  [[nodiscard]] bool lowerExternalFunctionCall(
      llvm::StringRef language,
      const ast::bmodelica::ExternalFunctionCall &externalFunctionCall,
      mlir::bmodelica::FunctionOp functionOp);

  [[nodiscard]] bool
  createImplicitExternalFunctionCall(const ast::bmodelica::Function &function);
};
} // namespace marco::codegen::lowering::bmodelica

#endif // MARCO_CODEGEN_LOWERING_BASEMODELICA_STANDARDFUNCTIONLOWERER_H
