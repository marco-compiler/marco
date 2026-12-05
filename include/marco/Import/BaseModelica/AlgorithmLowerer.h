#ifndef MARCO_IMPORT_ALGORITHMLOWERER_H
#define MARCO_IMPORT_ALGORITHMLOWERER_H

#include "marco/AST/BaseModelica/AST.h"
#include "marco/Import/BaseModelica/BridgeInterface.h"
#include "marco/Import/BaseModelica/Lowerer.h"

namespace marco::import::bmodelica {
class AlgorithmLowerer : public Lowerer {
public:
  explicit AlgorithmLowerer(BridgeInterface *bridge);

  [[nodiscard]] bool lower(const ast::bmodelica::Algorithm &algorithm) override;

protected:
  using Lowerer::lower;
};
} // namespace marco::import::bmodelica

#endif // MARCO_IMPORT_ALGORITHMLOWERER_H
