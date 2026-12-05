#ifndef MARCO_IMPORT_BASEMODELICA_BRIDGE_H
#define MARCO_IMPORT_BASEMODELICA_BRIDGE_H

#include "marco/AST/BaseModelica/AST.h"
#include "marco/Dialect/BaseModelica/IR/Dialect.h"
#include "marco/Import/BaseModelica/Results.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/MLIRContext.h"
#include <memory>

namespace marco::import::bmodelica {
class Bridge {
private:
  class Impl;
  std::unique_ptr<Impl> impl;

public:
  Bridge(mlir::MLIRContext &context);

  ~Bridge();

  [[nodiscard]] bool lower(const ast::bmodelica::Root &root);

  std::unique_ptr<mlir::ModuleOp> &getMLIRModule();
};
} // namespace marco::import::bmodelica

#endif // MARCO_IMPORT_BASEMODELICA_BRIDGE_H
