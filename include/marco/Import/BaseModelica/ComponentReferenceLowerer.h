#ifndef MARCO_IMPORT_BASEMODELICA_COMPONENTREFERENCELOWERER_H
#define MARCO_IMPORT_BASEMODELICA_COMPONENTREFERENCELOWERER_H

#include "marco/AST/BaseModelica/AST.h"
#include "marco/Import/BaseModelica/BridgeInterface.h"
#include "marco/Import/BaseModelica/Lowerer.h"

namespace marco::import::bmodelica {
class ComponentReferenceLowerer : public Lowerer {
public:
  explicit ComponentReferenceLowerer(BridgeInterface *bridge);

  std::optional<Results>
  lower(const ast::bmodelica::ComponentReference &componentReference) override;

private:
  std::optional<Reference>
  lowerSubscripts(Reference current,
                  const ast::bmodelica::ComponentReferenceEntry &entry,
                  bool isFirst, bool isLast);

protected:
  using Lowerer::lower;
};
} // namespace marco::import::bmodelica

#endif // MARCO_IMPORT_BASEMODELICA_COMPONENTREFERENCELOWERER_H
