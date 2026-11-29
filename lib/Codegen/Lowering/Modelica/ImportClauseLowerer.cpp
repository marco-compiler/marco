#include "marco/Codegen/Lowering/Modelica/ImportClauseLowerer.h"

using namespace ::marco;
using namespace ::marco::ast::modelica;
using namespace ::marco::codegen::lowering::modelica;
using namespace ::mlir::modelica;

namespace marco::codegen::lowering::modelica {
ImportClauseLowerer::ImportClauseLowerer(BridgeInterface *bridge)
    : Lowerer(bridge) {}

mlir::LogicalResult ImportClauseLowerer::lower(const ImportClause &clause) {
  auto importOp = createOp<ImportOp>(loc(clause));
  Name path = clause.getName();
  path.global = false;
  importOp.setPathAttr(getSymbolRef(path));
  importOp.setAccess(clause.isProtected() ? Access::Protected : Access::Public);

  switch (clause.getForm()) {
  case ImportClause::Form::Qualified:
    break;

  case ImportClause::Form::Renaming:
    importOp.setAliasAttr(mlir::FlatSymbolRefAttr::get(builder().getContext(),
                                                       clause.getAlias()));
    break;

  case ImportClause::Form::Unqualified:
    importOp.setUnqualified(true);
    break;

  case ImportClause::Form::Multiple: {
    llvm::SmallVector<mlir::Attribute> names;

    for (const std::string &name : clause.getImportedNames()) {
      names.push_back(
          mlir::FlatSymbolRefAttr::get(builder().getContext(), name));
    }

    importOp.setNamesAttr(builder().getArrayAttr(names));
    break;
  }
  }

  if (!clause.getDescription().text.empty()) {
    importOp.setDescriptionAttr(
        builder().getStringAttr(clause.getDescription().text));
  }

  return mlir::success();
}
} // namespace marco::codegen::lowering::modelica
