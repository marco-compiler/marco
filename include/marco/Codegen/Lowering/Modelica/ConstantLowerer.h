#ifndef MARCO_CODEGEN_LOWERING_MODELICA_CONSTANTLOWERER_H
#define MARCO_CODEGEN_LOWERING_MODELICA_CONSTANTLOWERER_H

#include "marco/AST/Modelica/AST.h"
#include "marco/Codegen/Lowering/Modelica/BridgeInterface.h"
#include "marco/Codegen/Lowering/Modelica/Lowerer.h"

namespace marco::codegen::lowering::modelica {
class ConstantLowerer : public Lowerer {
public:
  explicit ConstantLowerer(BridgeInterface *bridge);

  [[nodiscard]] mlir::FailureOr<mlir::Value>
  lower(const ast::modelica::IntegerLiteral &literal) override;

  [[nodiscard]] mlir::FailureOr<mlir::Value>
  lower(const ast::modelica::RealLiteral &literal) override;

  [[nodiscard]] mlir::FailureOr<mlir::Value>
  lower(const ast::modelica::StringLiteral &literal) override;

  [[nodiscard]] mlir::FailureOr<mlir::Value>
  lower(const ast::modelica::BooleanLiteral &literal) override;

protected:
  using Lowerer::lower;

private:
  mlir::FailureOr<mlir::Value> createConstant(mlir::Location location,
                                              mlir::TypedAttr value);

  /// Get the attribute of the unit of a literal, if any.
  mlir::StringAttr getUnit(const std::optional<std::string> &unit);
};
} // namespace marco::codegen::lowering::modelica

#endif // MARCO_CODEGEN_LOWERING_MODELICA_CONSTANTLOWERER_H
