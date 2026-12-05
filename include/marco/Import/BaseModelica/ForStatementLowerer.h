#ifndef MARCO_IMPORT_BASEMODELICA_FORSTATEMENTLOWERER_H
#define MARCO_IMPORT_BASEMODELICA_FORSTATEMENTLOWERER_H

#include "marco/AST/BaseModelica/AST.h"
#include "marco/Import/BaseModelica/BridgeInterface.h"
#include "marco/Import/BaseModelica/Lowerer.h"

namespace marco::import::bmodelica {
class ForStatementLowerer : public Lowerer {
public:
  explicit ForStatementLowerer(BridgeInterface *bridge);

  [[nodiscard]] bool
  lower(const ast::bmodelica::ForStatement &statement) override;

protected:
  using Lowerer::lower;

private:
  /// Lower the loops of the iterators starting from the given one, each nested
  /// within the previous one. The innermost loop contains the statements.
  [[nodiscard]] bool lowerLoop(const ast::bmodelica::ForStatement &statement,
                               size_t position,
                               llvm::ArrayRef<mlir::Value> inductionVars);

  /// Lower a bound or the step of a range, which must be an Integer, as an
  /// index.
  std::optional<mlir::Value>
  lowerRangeValue(const ast::bmodelica::Expression &expression);
};
} // namespace marco::import::bmodelica

#endif // MARCO_IMPORT_BASEMODELICA_FORSTATEMENTLOWERER_H
