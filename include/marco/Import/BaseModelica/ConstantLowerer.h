#ifndef MARCO_IMPORT_BASEMODELICA_CONSTANTLOWERER_H
#define MARCO_IMPORT_BASEMODELICA_CONSTANTLOWERER_H

#include "marco/AST/BaseModelica/AST.h"
#include "marco/Import/BaseModelica/BridgeInterface.h"
#include "marco/Import/BaseModelica/Lowerer.h"
#include <string>

namespace marco::import::bmodelica {
class ConstantLowerer : public Lowerer {
public:
  explicit ConstantLowerer(BridgeInterface *bridge);

  std::optional<Results>
  lower(const ast::bmodelica::Constant &constant) override;

  mlir::TypedAttr operator()(bool value);
  mlir::TypedAttr operator()(int64_t value);
  mlir::TypedAttr operator()(double value);
  mlir::TypedAttr operator()(std::string value);
};
} // namespace marco::import::bmodelica

#endif // MARCO_IMPORT_BASEMODELICA_CONSTANTLOWERER_H
