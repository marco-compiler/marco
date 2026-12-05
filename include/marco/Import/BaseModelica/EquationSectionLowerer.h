#ifndef MARCO_IMPORT_BASEMODELICA_EQUATIONSECTIONLOWERER_H
#define MARCO_IMPORT_BASEMODELICA_EQUATIONSECTIONLOWERER_H

#include "marco/AST/BaseModelica/AST.h"
#include "marco/Import/BaseModelica/BridgeInterface.h"
#include "marco/Import/BaseModelica/Lowerer.h"

namespace marco::import::bmodelica {
class EquationSectionLowerer : public Lowerer {
public:
  explicit EquationSectionLowerer(BridgeInterface *bridge);

  [[nodiscard]] bool
  lower(const ast::bmodelica::EquationSection &equationSection) override;

protected:
  using Lowerer::lower;
};
} // namespace marco::import::bmodelica

#endif // MARCO_IMPORT_BASEMODELICA_EQUATIONSECTIONLOWERER_H
