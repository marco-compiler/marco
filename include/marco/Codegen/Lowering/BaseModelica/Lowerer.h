#ifndef MARCO_CODEGEN_LOWERING_BASEMODELICA_LOWERER_H
#define MARCO_CODEGEN_LOWERING_BASEMODELICA_LOWERER_H

#include "marco/AST/BaseModelica/AST.h"
#include "marco/Codegen/Lowering/BaseModelica/BridgeInterface.h"
#include "marco/Codegen/Lowering/BaseModelica/LoweringContext.h"
#include "marco/Codegen/Lowering/BaseModelica/Results.h"
#include "marco/Dialect/BaseModelica/IR/Dialect.h"
#include "mlir/IR/Builders.h"

namespace marco::codegen::lowering::bmodelica {
class Lowerer : public BridgeInterface {
public:
  using LookupScopeGuard = LoweringContext::LookupScopeGuard;

  explicit Lowerer(BridgeInterface *bridge);

  ~Lowerer() override;

protected:
  /// Helper to convert an AST location to a MLIR location.
  mlir::Location loc(const SourcePosition &location);

  /// Helper to convert an AST location range to a MLIR location.
  mlir::Location loc(const SourceRange &location);

  /// Helper function to initialize visibleSymbols, adding all the declared
  /// symbols of type T that are visible from the given scope.
  template <typename... T>
  void getVisibleSymbols(mlir::Operation *scope,
                         std::set<std::string> &visibleSymbols) {
    return getVisibleSymbols(scope, visibleSymbols, [](mlir::Operation *op) {
      return mlir::isa<T...>(op);
    });
  }

  /// Helper function to initialize visibleSymbols, adding all the declared
  /// symbols that are visible from the given scope.
  void getVisibleSymbols(mlir::Operation *scope,
                         std::set<std::string> &visibleSymbols);

  /// @name Utility getters.
  /// {

  mlir::OpBuilder &builder();

  mlir::SymbolTableCollection &getSymbolTables();

  ScopedSymbolTable &getScopedSymbolTable();

  const ScopedSymbolTable &getScopedSymbolTable() const;

  mlir::Operation *getLookupScope() const;

  void pushLookupScope(mlir::Operation *lookupScope);

  mlir::Operation *getClass(const ast::bmodelica::Class &cls);

  mlir::SymbolRefAttr getSymbolRefFromRoot(mlir::Operation *symbol);

  mlir::Operation *resolveClassName(llvm::StringRef name,
                                    mlir::Operation *currentScope);

  std::optional<mlir::Operation *>
  resolveType(const ast::bmodelica::UserDefinedType &type,
              mlir::Operation *lookupScope);

  mlir::Operation *resolveTypeFromRoot(mlir::SymbolRefAttr name);

  mlir::Operation *resolveSymbolName(llvm::StringRef name,
                                     mlir::Operation *currentScope);

  template <typename... T>
  mlir::Operation *resolveSymbolName(llvm::StringRef name,
                                     mlir::Operation *currentScope) {
    return resolveSymbolName(name, currentScope, [](mlir::Operation *op) {
      return mlir::isa<T...>(op);
    });
  }

  mlir::Operation *
  resolveSymbolName(llvm::StringRef name, mlir::Operation *currentScope,
                    llvm::function_ref<bool(mlir::Operation *)> filterFn);

  std::optional<Reference> lookupVariable(llvm::StringRef name);

  void insertVariable(llvm::StringRef name, Reference reference);

  void insertVariableBuiltIn(llvm::StringRef name, Reference reference);

  bool isScalarType(mlir::Type type);

  /// Get whether all the values are numbers, or arrays or ranges of numbers.
  bool areNumeric(mlir::ValueRange values) const;

  /// }
  /// @name Iterations.
  /// The methods emit an error if the input is invalid.
  /// {

  struct LiteralRange {
    int64_t begin;
    int64_t end;
    int64_t step;
  };

  /// Get the range of an iterator, or a null pointer if it doesn't have one.
  const ast::bmodelica::Operation *
  getIterationRange(const ast::bmodelica::ForIndex &index);

  /// Get the range of an iterator whose bounds and step must be literals.
  std::optional<LiteralRange>
  getLiteralRange(const ast::bmodelica::ForIndex &index);

  /// }
  /// @name Statements.
  /// {

  /// Erase the operations following a break or return statement in a block, as
  /// they are unreachable and those statements must terminate it.
  void eraseUnreachableOps(mlir::Block &block);

  /// }
  /// @name Forwarded methods.
  /// {

  LoweringContext &getContext() override;

  const LoweringContext &getContext() const override;

  mlir::Operation *getRoot() const override;

  virtual void declare(const ast::bmodelica::Class &node) override;

  virtual void declare(const ast::bmodelica::Model &node) override;

  virtual void declare(const ast::bmodelica::Package &node) override;

  virtual void declare(const ast::bmodelica::PartialDerFunction &node) override;

  virtual void declare(const ast::bmodelica::Record &node) override;

  virtual void declare(const ast::bmodelica::StandardFunction &node) override;

  [[nodiscard]] virtual bool
  declareVariables(const ast::bmodelica::Class &node) override;

  [[nodiscard]] virtual bool
  declareVariables(const ast::bmodelica::Model &model) override;

  [[nodiscard]] virtual bool
  declareVariables(const ast::bmodelica::Package &package) override;

  [[nodiscard]] virtual bool
  declareVariables(const ast::bmodelica::PartialDerFunction &function) override;

  [[nodiscard]] virtual bool
  declareVariables(const ast::bmodelica::Record &record) override;

  [[nodiscard]] virtual bool
  declareVariables(const ast::bmodelica::StandardFunction &function) override;

  [[nodiscard]] virtual bool
  declare(const ast::bmodelica::Member &node) override;

  [[nodiscard]] virtual bool lower(const ast::bmodelica::Class &node) override;

  [[nodiscard]] virtual bool lower(const ast::bmodelica::Model &node) override;

  [[nodiscard]] virtual bool
  lower(const ast::bmodelica::Package &node) override;

  [[nodiscard]] virtual bool
  lower(const ast::bmodelica::PartialDerFunction &node) override;

  [[nodiscard]] virtual bool lower(const ast::bmodelica::Record &node) override;

  [[nodiscard]] virtual bool
  lower(const ast::bmodelica::StandardFunction &node) override;

  [[nodiscard]] virtual bool
  lowerClassBody(const ast::bmodelica::Class &node) override;

  [[nodiscard]] virtual bool
  createBindingEquation(const ast::bmodelica::Member &variable,
                        const ast::bmodelica::Expression &expression) override;

  [[nodiscard]] virtual bool
  lowerStartAttribute(mlir::SymbolRefAttr variable,
                      const ast::bmodelica::Expression &expression, bool fixed,
                      bool each) override;

  virtual std::optional<Results>
  lower(const ast::bmodelica::Expression &expression) override;

  virtual std::optional<Results>
  lower(const ast::bmodelica::ArrayGenerator &node) override;

  virtual std::optional<Results>
  lower(const ast::bmodelica::Call &node) override;

  virtual std::optional<Results>
  lower(const ast::bmodelica::Constant &constant) override;

  virtual std::optional<Results>
  lower(const ast::bmodelica::Operation &operation) override;

  virtual std::optional<Results>
  lower(const ast::bmodelica::ComponentReference &componentReference) override;

  virtual std::optional<Results>
  lower(const ast::bmodelica::Tuple &tuple) override;

  virtual std::optional<Results>
  lower(const ast::bmodelica::Subscript &subscript) override;

  [[nodiscard]] virtual bool
  lower(const ast::bmodelica::EquationSection &node) override;

  [[nodiscard]] virtual bool
  lower(const ast::bmodelica::Equation &equation) override;

  [[nodiscard]] virtual bool
  lower(const ast::bmodelica::CallEquation &equation) override;

  [[nodiscard]] virtual bool
  lower(const ast::bmodelica::EqualityEquation &equation) override;

  [[nodiscard]] virtual bool
  lower(const ast::bmodelica::ForEquation &equation) override;

  [[nodiscard]] virtual bool
  lower(const ast::bmodelica::IfEquation &equation) override;

  [[nodiscard]] virtual bool
  lower(const ast::bmodelica::WhenEquation &equation) override;

  [[nodiscard]] virtual bool
  lower(const ast::bmodelica::Algorithm &node) override;

  [[nodiscard]] virtual bool
  lower(const ast::bmodelica::Statement &node) override;

  [[nodiscard]] virtual bool
  lower(const ast::bmodelica::AssignmentStatement &statement) override;

  [[nodiscard]] virtual bool lowerAssignmentToComponentReference(
      mlir::Location assignmentLoc,
      const ast::bmodelica::ComponentReference &destination,
      mlir::Value value) override;

  [[nodiscard]] virtual bool
  lower(const ast::bmodelica::BreakStatement &statement) override;

  [[nodiscard]] virtual bool
  lower(const ast::bmodelica::CallStatement &statement) override;

  [[nodiscard]] virtual bool
  lower(const ast::bmodelica::ForStatement &statement) override;

  [[nodiscard]] virtual bool
  lower(const ast::bmodelica::IfStatement &statement) override;

  [[nodiscard]] virtual bool
  lower(const ast::bmodelica::ReturnStatement &statement) override;

  [[nodiscard]] virtual bool
  lower(const ast::bmodelica::WhenStatement &statement) override;

  [[nodiscard]] virtual bool
  lower(const ast::bmodelica::WhileStatement &statement) override;

  /// }
  /// @name Expressions.
  /// The methods emit an error if the input is invalid.
  /// {

  /// Lower an expression which must have exactly one value.
  std::optional<mlir::Value>
  lowerSingleValue(const ast::bmodelica::Expression &expression);

  /// Check that a value can receive the given number of subscripts.
  [[nodiscard]] bool verifyCanBeSubscripted(mlir::Location location,
                                            mlir::Value value,
                                            size_t numOfSubscripts);

  /// Check that the type of the result of a numeric operation can be inferred
  /// from its operands, as its creation would abort otherwise.
  template <typename OpTy>
  [[nodiscard]] bool verifyResultTypeInferable(mlir::Location location,
                                               mlir::ValueRange operands,
                                               llvm::StringRef name) {
    llvm::SmallVector<mlir::Type> types;
    mlir::MLIRContext *context = builder().getContext();

    if (areNumeric(operands) &&
        mlir::succeeded(OpTy::inferReturnTypes(
            context, location, operands, mlir::DictionaryAttr::get(context),
            nullptr, {}, types))) {
      return true;
    }

    emitOperandTypesError(location, operands, name);
    return false;
  }

  /// }
  /// @name Error messages.
  /// {

  void emitUndeclaredClassError(llvm::StringRef name,
                                mlir::Location location) const;

  void emitUndeclaredFunctionError(llvm::StringRef name,
                                   mlir::Location location,
                                   int64_t numArguments) const;

  void emitUndeclaredTypeError(llvm::StringRef name,
                               mlir::Location location) const;

  void emitUndeclaredVariableError(llvm::StringRef name,
                                   mlir::Location location) const;

  void emitUndeclaredComponentError(llvm::StringRef name,
                                    mlir::Location location,
                                    mlir::Operation *parent) const;

  /// Emit the error for an operation whose operands have invalid types.
  void emitOperandTypesError(mlir::Location location, mlir::ValueRange operands,
                             llvm::StringRef name) const;

private:
  void
  emitUndeclaredSymbolError(llvm::StringRef name, mlir::Location location,
                            const llvm::StringSet<> &availableSymbols = {},
                            unsigned int maxDistance =
                                std::numeric_limits<unsigned int>::max()) const;

  llvm::StringSet<>
  getAllClassNames(llvm::function_ref<bool(mlir::Operation *)> filterFn) const;

  llvm::StringSet<> getAllFunctionNames(
      llvm::function_ref<bool(mlir::Operation *)> filterFn) const;

  llvm::StringSet<> getClassNamesWithRoot(
      mlir::Operation *root,
      llvm::function_ref<bool(mlir::Operation *)> filterFn,
      llvm::function_ref<bool(mlir::Operation *)> visitFn) const;

  llvm::StringSet<> getClassNamesVisibleFromScope(
      mlir::Operation *scope,
      llvm::function_ref<bool(mlir::Operation *)> filterFn) const;

  llvm::StringSet<> getFunctionNamesVisibleFromScope(
      mlir::Operation *scope,
      llvm::function_ref<bool(mlir::Operation *)> filterFn) const;

  /// }

private:
  BridgeInterface *bridge;
};
} // namespace marco::codegen::lowering::bmodelica

#endif // MARCO_CODEGEN_LOWERING_BASEMODELICA_LOWERER_H
