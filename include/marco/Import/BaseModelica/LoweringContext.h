#ifndef MARCO_IMPORT_BASEMODELICA_LOWERINGCONTEXT_H
#define MARCO_IMPORT_BASEMODELICA_LOWERINGCONTEXT_H

#include "marco/Import/BaseModelica/Reference.h"
#include "marco/Import/BaseModelica/ScopedSymbolTable.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/MLIRContext.h"

namespace marco::import::bmodelica {
class LoweringContext {
public:
  class LookupScopeGuard {
  public:
    LookupScopeGuard(LoweringContext *context);

    ~LookupScopeGuard();

  private:
    LoweringContext *context;
    size_t size;
  };

  LoweringContext(mlir::MLIRContext &context);

  mlir::OpBuilder &getBuilder();

  mlir::SymbolTableCollection &getSymbolTables();

  ScopedSymbolTable &getScopedSymbolTable();

  const ScopedSymbolTable &getScopedSymbolTable() const;

  mlir::Operation *getLookupScope() const;

  void pushLookupScope(mlir::Operation *lookupScope);

private:
  /// The builder is a helper class to create IR inside a function. The
  /// builder is stateful, in particular it keeps an "insertion point",
  /// that is where the next operations will be introduced.
  mlir::OpBuilder builder;

  mlir::SymbolTableCollection symbolTables;
  ScopedSymbolTable scopedSymbolTable;
  llvm::SmallVector<mlir::Operation *> lookupScopes;
};
} // namespace marco::import::bmodelica

#endif // MARCO_IMPORT_BASEMODELICA_LOWERINGCONTEXT_H
