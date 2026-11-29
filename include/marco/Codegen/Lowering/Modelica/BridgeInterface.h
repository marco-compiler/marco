#ifndef MARCO_CODEGEN_LOWERING_MODELICA_BRIDGEINTERFACE_H
#define MARCO_CODEGEN_LOWERING_MODELICA_BRIDGEINTERFACE_H

#include "marco/AST/Modelica/AST.h"
#include "marco/Codegen/Lowering/Modelica/LoweringContext.h"
#include "mlir/IR/Value.h"
#include "mlir/Support/LogicalResult.h"
#include <optional>

namespace marco::codegen::lowering::modelica {
/// Interface through which the lowerers of the Modelica AST lower the nodes
/// they don't handle, each kind of node being lowered by its own lowerer.
class BridgeInterface {
public:
  virtual ~BridgeInterface();

  virtual LoweringContext &getContext() = 0;

  //===-------------------------------------------------------------------===//
  // Classes and elements
  //===-------------------------------------------------------------------===//

  /// Lower a class of the class tree. Failures are reported, and the class
  /// is omitted from the output.
  virtual void lowerClass(ClassNode *classNode) = 0;

  /// Lower a class definition. The node is null for classes declared within
  /// modifications, in which case the scope is the one enclosing the
  /// modification.
  [[nodiscard]] virtual mlir::LogicalResult lowerClassDefinition(
      const ast::modelica::ClassDefinition &definition, ClassNode *classNode,
      ClassNode *classScope, const ast::modelica::ElementPrefixes &prefixes,
      bool isEach, const ast::modelica::ConstrainingClause *constraint) = 0;

  /// Lower an element of a class.
  [[nodiscard]] virtual mlir::LogicalResult
  lowerElement(const ast::modelica::Node &element, ClassNode *classNode) = 0;

  [[nodiscard]] virtual mlir::LogicalResult
  lower(const ast::modelica::ComponentClause &clause, ClassNode *classNode) = 0;

  /// Lower the declaration of a component.
  [[nodiscard]] virtual mlir::LogicalResult
  lowerComponent(const ast::modelica::ComponentClause &clause,
                 const ast::modelica::ComponentDeclaration &declaration,
                 const ast::modelica::ElementPrefixes &prefixes, bool isEach,
                 const Element &element,
                 const ast::modelica::ConstrainingClause *constraint) = 0;

  [[nodiscard]] virtual mlir::LogicalResult
  lower(const ast::modelica::ExtendsClause &clause) = 0;

  [[nodiscard]] virtual mlir::LogicalResult
  lower(const ast::modelica::ImportClause &clause) = 0;

  [[nodiscard]] virtual mlir::LogicalResult
  lower(const ast::modelica::ExternalClause &clause) = 0;

  [[nodiscard]] virtual mlir::LogicalResult
  lower(const ast::modelica::EquationSection &section) = 0;

  [[nodiscard]] virtual mlir::LogicalResult
  lower(const ast::modelica::AlgorithmSection &section) = 0;

  //===-------------------------------------------------------------------===//
  // Modifications
  //===-------------------------------------------------------------------===//

  /// Lower the arguments of a class modification into the given region.
  [[nodiscard]] virtual mlir::LogicalResult
  lowerClassModification(const ast::modelica::ClassModification &modification,
                         mlir::Region &region) = 0;

  /// Lower a modification into the given region.
  [[nodiscard]] virtual mlir::LogicalResult
  lowerModification(const ast::modelica::Modification &modification,
                    mlir::Region &region) = 0;

  [[nodiscard]] virtual mlir::LogicalResult
  lower(const ast::modelica::Argument &argument) = 0;

  [[nodiscard]] virtual mlir::LogicalResult
  lower(const ast::modelica::ElementModification &modification) = 0;

  [[nodiscard]] virtual mlir::LogicalResult
  lower(const ast::modelica::ElementRedeclaration &redeclaration) = 0;

  [[nodiscard]] virtual mlir::LogicalResult
  lower(const ast::modelica::InheritanceModification &modification) = 0;

  //===-------------------------------------------------------------------===//
  // Equations
  //===-------------------------------------------------------------------===//

  [[nodiscard]] virtual mlir::LogicalResult
  lower(const ast::modelica::Equation &equation) = 0;

  [[nodiscard]] virtual mlir::LogicalResult
  lower(const ast::modelica::EqualityEquation &equation) = 0;

  [[nodiscard]] virtual mlir::LogicalResult
  lower(const ast::modelica::CallEquation &equation) = 0;

  [[nodiscard]] virtual mlir::LogicalResult
  lower(const ast::modelica::ConnectEquation &equation) = 0;

  [[nodiscard]] virtual mlir::LogicalResult
  lower(const ast::modelica::IfEquation &equation) = 0;

  [[nodiscard]] virtual mlir::LogicalResult
  lower(const ast::modelica::WhenEquation &equation) = 0;

  [[nodiscard]] virtual mlir::LogicalResult
  lower(const ast::modelica::ForEquation &equation) = 0;

  //===-------------------------------------------------------------------===//
  // Statements
  //===-------------------------------------------------------------------===//

  [[nodiscard]] virtual mlir::LogicalResult
  lower(const ast::modelica::Statement &statement) = 0;

  [[nodiscard]] virtual mlir::LogicalResult
  lower(const ast::modelica::AssignmentStatement &statement) = 0;

  [[nodiscard]] virtual mlir::LogicalResult
  lower(const ast::modelica::MultipleAssignmentStatement &statement) = 0;

  [[nodiscard]] virtual mlir::LogicalResult
  lower(const ast::modelica::CallStatement &statement) = 0;

  [[nodiscard]] virtual mlir::LogicalResult
  lower(const ast::modelica::BreakStatement &statement) = 0;

  [[nodiscard]] virtual mlir::LogicalResult
  lower(const ast::modelica::ReturnStatement &statement) = 0;

  [[nodiscard]] virtual mlir::LogicalResult
  lower(const ast::modelica::IfStatement &statement) = 0;

  [[nodiscard]] virtual mlir::LogicalResult
  lower(const ast::modelica::WhenStatement &statement) = 0;

  [[nodiscard]] virtual mlir::LogicalResult
  lower(const ast::modelica::ForStatement &statement) = 0;

  [[nodiscard]] virtual mlir::LogicalResult
  lower(const ast::modelica::WhileStatement &statement) = 0;

  //===-------------------------------------------------------------------===//
  // Expressions
  //===-------------------------------------------------------------------===//

  [[nodiscard]] virtual mlir::FailureOr<llvm::SmallVector<mlir::Value>>
  lower(const ast::modelica::Expression &expression) = 0;

  [[nodiscard]] virtual mlir::FailureOr<mlir::Value>
  lower(const ast::modelica::IntegerLiteral &literal) = 0;

  [[nodiscard]] virtual mlir::FailureOr<mlir::Value>
  lower(const ast::modelica::RealLiteral &literal) = 0;

  [[nodiscard]] virtual mlir::FailureOr<mlir::Value>
  lower(const ast::modelica::StringLiteral &literal) = 0;

  [[nodiscard]] virtual mlir::FailureOr<mlir::Value>
  lower(const ast::modelica::BooleanLiteral &literal) = 0;

  [[nodiscard]] virtual mlir::FailureOr<mlir::Value>
  lower(const ast::modelica::Time &time) = 0;

  [[nodiscard]] virtual mlir::FailureOr<mlir::Value>
  lower(const ast::modelica::End &end) = 0;

  [[nodiscard]] virtual mlir::FailureOr<mlir::Value>
  lower(const ast::modelica::ComponentReference &reference) = 0;

  [[nodiscard]] virtual mlir::FailureOr<mlir::Value>
  lower(const ast::modelica::UnaryOperation &operation) = 0;

  [[nodiscard]] virtual mlir::FailureOr<mlir::Value>
  lower(const ast::modelica::BinaryOperation &operation) = 0;

  [[nodiscard]] virtual mlir::FailureOr<mlir::Value>
  lower(const ast::modelica::Range &range) = 0;

  [[nodiscard]] virtual mlir::FailureOr<mlir::Value>
  lower(const ast::modelica::IfExpression &ifExpression) = 0;

  [[nodiscard]] virtual mlir::FailureOr<llvm::SmallVector<mlir::Value>>
  lower(const ast::modelica::Call &call) = 0;

  /// Lower the call to the function of an overloaded operator of the operator
  /// records of the operands. Operands that are not records may be converted
  /// to records by the overloaded constructors. The result is empty if no
  /// operand is an operator record.
  [[nodiscard]] virtual mlir::FailureOr<std::optional<mlir::Value>>
  lowerOverloadedOperator(llvm::StringRef name, mlir::ValueRange operands,
                          mlir::Location location) = 0;

  /// Lower a call to a built-in function or operator, if the callee is one.
  /// Returns std::nullopt if the callee is not a built-in function.
  [[nodiscard]] virtual std::optional<
      mlir::FailureOr<llvm::SmallVector<mlir::Value>>>
  lowerBuiltinCall(const ast::modelica::Call &call) = 0;

  /// Lower an array constructor with iterators. The last iterator varies along
  /// the outermost dimension.
  [[nodiscard]] virtual mlir::FailureOr<mlir::Value>
  lowerArrayFor(const ast::modelica::Call &call) = 0;

  [[nodiscard]] virtual mlir::FailureOr<mlir::Value>
  lower(const ast::modelica::ArrayConstructor &constructor) = 0;

  [[nodiscard]] virtual mlir::FailureOr<mlir::Value>
  lower(const ast::modelica::ArrayConcatenation &concatenation) = 0;

  [[nodiscard]] virtual mlir::FailureOr<mlir::Value>
  lower(const ast::modelica::Subscripted &subscripted) = 0;

  /// Lower the subscripts applied to a value, starting from the dimension
  /// following the given number of leading dimensions, which are selected
  /// entirely.
  [[nodiscard]] virtual mlir::FailureOr<mlir::Value> lowerSubscripts(
      mlir::Value array,
      ast::modelica::ChildrenRef<ast::modelica::Expression> subscripts,
      mlir::Location location, size_t leadingDims = 0) = 0;

  [[nodiscard]] virtual mlir::FailureOr<mlir::Value>
  lower(const ast::modelica::MemberAccess &access) = 0;

  /// Lower the access to a member of an object.
  [[nodiscard]] virtual mlir::FailureOr<mlir::Value>
  lowerMemberAccess(mlir::Value object, llvm::StringRef member,
                    mlir::Location location) = 0;
};
} // namespace marco::codegen::lowering::modelica

#endif // MARCO_CODEGEN_LOWERING_MODELICA_BRIDGEINTERFACE_H
