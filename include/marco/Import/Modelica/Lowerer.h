#ifndef MARCO_IMPORT_MODELICA_LOWERER_H
#define MARCO_IMPORT_MODELICA_LOWERER_H

#include "marco/AST/Modelica/AST.h"
#include "marco/Dialect/Modelica/IR/Dialect.h"
#include "marco/Import/Modelica/BridgeInterface.h"
#include "marco/Import/Modelica/LoweringContext.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/TypeUtilities.h"

namespace marco::import::modelica {
/// Base class of the lowerers of the Modelica AST. The nodes that a lowerer
/// doesn't handle are lowered through the bridge, which forwards them to the
/// lowerer of their kind.
class Lowerer : public BridgeInterface {
public:
  explicit Lowerer(BridgeInterface *bridge);

  ~Lowerer() override;

  LoweringContext &getContext() override;

  //===-------------------------------------------------------------------===//
  // Forwarded methods
  //
  // The nodes are lowered through the bridge, so that the lowerer handling
  // their kind is used.
  //===-------------------------------------------------------------------===//

  // Classes and elements.

  void lowerClass(ClassNode *classNode) override;

  [[nodiscard]] mlir::LogicalResult lowerClassDefinition(
      const ast::modelica::ClassDefinition &definition, ClassNode *classNode,
      ClassNode *classScope, const ast::modelica::ElementPrefixes &prefixes,
      bool isEach,
      const ast::modelica::ConstrainingClause *constraint) override;

  [[nodiscard]] mlir::LogicalResult
  lowerElement(const ast::modelica::Node &element,
               ClassNode *classNode) override;

  [[nodiscard]] mlir::LogicalResult
  lower(const ast::modelica::ComponentClause &clause,
        ClassNode *classNode) override;

  [[nodiscard]] mlir::LogicalResult
  lowerComponent(const ast::modelica::ComponentClause &clause,
                 const ast::modelica::ComponentDeclaration &declaration,
                 const ast::modelica::ElementPrefixes &prefixes, bool isEach,
                 const Element &element,
                 const ast::modelica::ConstrainingClause *constraint) override;

  [[nodiscard]] mlir::LogicalResult
  lower(const ast::modelica::ExtendsClause &clause) override;

  [[nodiscard]] mlir::LogicalResult
  lower(const ast::modelica::ImportClause &clause) override;

  [[nodiscard]] mlir::LogicalResult
  lower(const ast::modelica::ExternalClause &clause) override;

  [[nodiscard]] mlir::LogicalResult
  lower(const ast::modelica::EquationSection &section) override;

  [[nodiscard]] mlir::LogicalResult
  lower(const ast::modelica::AlgorithmSection &section) override;

  // Modifications.

  [[nodiscard]] mlir::LogicalResult
  lowerClassModification(const ast::modelica::ClassModification &modification,
                         mlir::Region &region) override;

  [[nodiscard]] mlir::LogicalResult
  lowerModification(const ast::modelica::Modification &modification,
                    mlir::Region &region) override;

  [[nodiscard]] mlir::LogicalResult
  lower(const ast::modelica::Argument &argument) override;

  [[nodiscard]] mlir::LogicalResult
  lower(const ast::modelica::ElementModification &modification) override;

  [[nodiscard]] mlir::LogicalResult
  lower(const ast::modelica::ElementRedeclaration &redeclaration) override;

  [[nodiscard]] mlir::LogicalResult
  lower(const ast::modelica::InheritanceModification &modification) override;

  // Equations.

  [[nodiscard]] mlir::LogicalResult
  lower(const ast::modelica::Equation &equation) override;

  [[nodiscard]] mlir::LogicalResult
  lower(const ast::modelica::EqualityEquation &equation) override;

  [[nodiscard]] mlir::LogicalResult
  lower(const ast::modelica::CallEquation &equation) override;

  [[nodiscard]] mlir::LogicalResult
  lower(const ast::modelica::ConnectEquation &equation) override;

  [[nodiscard]] mlir::LogicalResult
  lower(const ast::modelica::IfEquation &equation) override;

  [[nodiscard]] mlir::LogicalResult
  lower(const ast::modelica::WhenEquation &equation) override;

  [[nodiscard]] mlir::LogicalResult
  lower(const ast::modelica::ForEquation &equation) override;

  // Statements.

  [[nodiscard]] mlir::LogicalResult
  lower(const ast::modelica::Statement &statement) override;

  [[nodiscard]] mlir::LogicalResult
  lower(const ast::modelica::AssignmentStatement &statement) override;

  [[nodiscard]] mlir::LogicalResult
  lower(const ast::modelica::MultipleAssignmentStatement &statement) override;

  [[nodiscard]] mlir::LogicalResult
  lower(const ast::modelica::CallStatement &statement) override;

  [[nodiscard]] mlir::LogicalResult
  lower(const ast::modelica::BreakStatement &statement) override;

  [[nodiscard]] mlir::LogicalResult
  lower(const ast::modelica::ReturnStatement &statement) override;

  [[nodiscard]] mlir::LogicalResult
  lower(const ast::modelica::IfStatement &statement) override;

  [[nodiscard]] mlir::LogicalResult
  lower(const ast::modelica::WhenStatement &statement) override;

  [[nodiscard]] mlir::LogicalResult
  lower(const ast::modelica::ForStatement &statement) override;

  [[nodiscard]] mlir::LogicalResult
  lower(const ast::modelica::WhileStatement &statement) override;

  // Expressions.

  [[nodiscard]] mlir::FailureOr<llvm::SmallVector<mlir::Value>>
  lower(const ast::modelica::Expression &expression) override;

  [[nodiscard]] mlir::FailureOr<mlir::Value>
  lower(const ast::modelica::IntegerLiteral &literal) override;

  [[nodiscard]] mlir::FailureOr<mlir::Value>
  lower(const ast::modelica::RealLiteral &literal) override;

  [[nodiscard]] mlir::FailureOr<mlir::Value>
  lower(const ast::modelica::StringLiteral &literal) override;

  [[nodiscard]] mlir::FailureOr<mlir::Value>
  lower(const ast::modelica::BooleanLiteral &literal) override;

  [[nodiscard]] mlir::FailureOr<mlir::Value>
  lower(const ast::modelica::Time &time) override;

  [[nodiscard]] mlir::FailureOr<mlir::Value>
  lower(const ast::modelica::End &end) override;

  [[nodiscard]] mlir::FailureOr<mlir::Value>
  lower(const ast::modelica::ComponentReference &reference) override;

  [[nodiscard]] mlir::FailureOr<mlir::Value>
  lower(const ast::modelica::UnaryOperation &operation) override;

  [[nodiscard]] mlir::FailureOr<mlir::Value>
  lower(const ast::modelica::BinaryOperation &operation) override;

  [[nodiscard]] mlir::FailureOr<mlir::Value>
  lower(const ast::modelica::Range &range) override;

  [[nodiscard]] mlir::FailureOr<mlir::Value>
  lower(const ast::modelica::IfExpression &ifExpression) override;

  [[nodiscard]] mlir::FailureOr<llvm::SmallVector<mlir::Value>>
  lower(const ast::modelica::Call &call) override;

  [[nodiscard]] mlir::FailureOr<std::optional<mlir::Value>>
  lowerOverloadedOperator(llvm::StringRef name, mlir::ValueRange operands,
                          mlir::Location location) override;

  [[nodiscard]] std::optional<mlir::FailureOr<llvm::SmallVector<mlir::Value>>>
  lowerBuiltinCall(const ast::modelica::Call &call) override;

  [[nodiscard]] mlir::FailureOr<mlir::Value>
  lowerArrayFor(const ast::modelica::Call &call) override;

  [[nodiscard]] mlir::FailureOr<mlir::Value>
  lower(const ast::modelica::ArrayConstructor &constructor) override;

  [[nodiscard]] mlir::FailureOr<mlir::Value>
  lower(const ast::modelica::ArrayConcatenation &concatenation) override;

  [[nodiscard]] mlir::FailureOr<mlir::Value>
  lower(const ast::modelica::Subscripted &subscripted) override;

  [[nodiscard]] mlir::FailureOr<mlir::Value> lowerSubscripts(
      mlir::Value array,
      ast::modelica::ChildrenRef<ast::modelica::Expression> subscripts,
      mlir::Location location, size_t leadingDims = 0) override;

  [[nodiscard]] mlir::FailureOr<mlir::Value>
  lower(const ast::modelica::MemberAccess &access) override;

  [[nodiscard]] mlir::FailureOr<mlir::Value>
  lowerMemberAccess(mlir::Value object, llvm::StringRef member,
                    mlir::Location location) override;

protected:
  //===-------------------------------------------------------------------===//
  // Utilities
  //===-------------------------------------------------------------------===//

  mlir::OpBuilder &builder();

  ClassTree &getClassTree();

  ClassNode *getScope() const;

  void setScope(ClassNode *scope);

  mlir::Location loc(const ast::ASTNode &node);
  mlir::Location loc(const SourceRange &range);

  /// Emit an error and return failure.
  mlir::LogicalResult emitError(mlir::Location location,
                                const llvm::Twine &message);

  /// Get the symbol reference corresponding to a name as written in the
  /// source code. Global names are rooted at ".".
  mlir::SymbolRefAttr getSymbolRef(const ast::modelica::Name &name);

  /// Get the absolute path of a class.
  mlir::SymbolRefAttr getAbsoluteSymbolRef(ClassNode *classNode);

  /// Convert an annotation into a dictionary attribute.
  mlir::DictionaryAttr
  getAnnotation(const ast::modelica::ClassModification *annotation);

  /// Get the suggestion of the closest name among the candidates, for the
  /// diagnostics of the unknown names, or an empty string if none is close.
  static std::string getSuggestion(llvm::StringRef name,
                                   llvm::ArrayRef<std::string> candidates);

  /// Get the suggestion for an unknown name used in the current scope, either
  /// as a value or as a class.
  std::string getNameSuggestion(llvm::StringRef name, bool isValue);

  /// Iterators visible in the current scope.
  void pushIterator(llvm::StringRef name, mlir::Value value);
  void popIterator();
  mlir::Value lookupIterator(llvm::StringRef name) const;

  /// Create an operation without operands and results, with the given number
  /// of empty regions. The attributes are expected to be set afterwards.
  template <typename Op>
  Op createOp(mlir::Location location, unsigned numRegions = 0) {
    mlir::OperationState state(location, Op::getOperationName());

    for (unsigned i = 0; i < numRegions; ++i) {
      state.addRegion();
    }

    return mlir::cast<Op>(builder().create(state));
  }

  /// Create an operation whose result type is inferred, reporting an error
  /// if the inference fails.
  template <typename Op>
  mlir::FailureOr<mlir::Value>
  createInferred(mlir::Location location, mlir::ValueRange operands,
                 llvm::ArrayRef<mlir::NamedAttribute> attributes = {}) {
    llvm::SmallVector<mlir::Type, 1> types;

    if (mlir::failed(Op::inferReturnTypes(
            builder().getContext(), location, operands,
            builder().getDictionaryAttr(attributes),
            mlir::OpaqueProperties(nullptr), mlir::RegionRange(), types))) {
      return mlir::failure();
    }

    return builder()
        .create<Op>(location, types, operands, attributes)
        .getResult();
  }

  /// Follow the short class definitions aliasing other classes.
  ClassNode *followAliases(ClassNode *classNode);

  /// Get the function whose inputs and outputs are the ones of a partial
  /// derivative of functions, following the chain of the derivative
  /// definitions. Returns the class itself if it's not a derivative
  /// definition, and an error message if the chain can't be followed.
  llvm::Expected<ClassNode *> getDerivedFunction(ClassNode *classNode);

  //===-------------------------------------------------------------------===//
  // Expressions
  //===-------------------------------------------------------------------===//

  /// Lower an expression producing exactly one value. The first output of
  /// the functions with multiple outputs is used.
  mlir::FailureOr<mlir::Value>
  lowerExpression(const ast::modelica::Expression &expression);

  /// Lower the array subscripts of a declaration into dimension attributes,
  /// computing the expressions within the given region.
  mlir::LogicalResult
  lowerDimensions(llvm::ArrayRef<const ast::modelica::Expression *> subscripts,
                  llvm::SmallVectorImpl<mlir::Attribute> &dimensions,
                  mlir::Region &region, mlir::Location location);

  /// Convert an index, or a vector of indices, from the one-based indexing
  /// of the language to the zero-based one of the dialect. Boolean and
  /// enumeration indices are left unchanged.
  mlir::FailureOr<mlir::Value> toZeroBasedIndex(mlir::Value index,
                                                mlir::Location location);

  /// Collect the arguments of a call to a built-in function, placing the
  /// named arguments according to the given parameter names. Trailing
  /// arguments may be omitted, as long as at least the given number of
  /// arguments is present.
  mlir::FailureOr<llvm::SmallVector<const ast::modelica::Expression *>>
  getBuiltinArguments(const ast::modelica::Call &call,
                      llvm::ArrayRef<llvm::StringRef> parameters,
                      size_t minArguments);

  //===-------------------------------------------------------------------===//
  // Equations and statements
  //===-------------------------------------------------------------------===//

  mlir::LogicalResult
  lowerEquations(ast::modelica::ChildrenRef<ast::modelica::Equation> equations);

  mlir::LogicalResult lowerStatements(
      ast::modelica::ChildrenRef<ast::modelica::Statement> statements);

  //===-------------------------------------------------------------------===//
  // Types
  //===-------------------------------------------------------------------===//

  /// Get the type of the values of a class.
  mlir::FailureOr<mlir::Type> getClassType(ClassNode *classNode,
                                           mlir::Location location);

  /// Get the type of the values of a component.
  mlir::FailureOr<mlir::Type> getComponentType(const Element &component);

  /// Get the class of the elements of an object type.
  ClassNode *getObjectClass(mlir::Type type);

private:
  /// Compute the type of the values of a component, without looking at the
  /// cache.
  mlir::FailureOr<mlir::Type> computeComponentType(const Element &component);

  /// Get the size of an array dimension, as determined statically.
  int64_t getStaticDimension(const ast::modelica::Expression &subscript,
                             ClassNode *scope);

  /// Convert the value of an annotation into an attribute. Expressions that
  /// can't be represented by builtin attributes are converted to unit
  /// attributes.
  mlir::Attribute
  getAnnotationValue(const ast::modelica::Expression &expression);

private:
  BridgeInterface *bridge;
};
} // namespace marco::import::modelica

#endif // MARCO_IMPORT_MODELICA_LOWERER_H
