#include "marco/Import/Modelica/Bridge.h"
#include "marco/Import/Modelica/AlgorithmSectionLowerer.h"
#include "marco/Import/Modelica/ArrayConcatenationLowerer.h"
#include "marco/Import/Modelica/ArrayConstructorLowerer.h"
#include "marco/Import/Modelica/AssignmentStatementLowerer.h"
#include "marco/Import/Modelica/BinaryOperationLowerer.h"
#include "marco/Import/Modelica/BreakStatementLowerer.h"
#include "marco/Import/Modelica/BridgeInterface.h"
#include "marco/Import/Modelica/BuiltinCallLowerer.h"
#include "marco/Import/Modelica/CallEquationLowerer.h"
#include "marco/Import/Modelica/CallLowerer.h"
#include "marco/Import/Modelica/CallStatementLowerer.h"
#include "marco/Import/Modelica/ClassLowerer.h"
#include "marco/Import/Modelica/ComponentLowerer.h"
#include "marco/Import/Modelica/ComponentReferenceLowerer.h"
#include "marco/Import/Modelica/ConnectEquationLowerer.h"
#include "marco/Import/Modelica/ConstantLowerer.h"
#include "marco/Import/Modelica/ElementLowerer.h"
#include "marco/Import/Modelica/ElementModificationLowerer.h"
#include "marco/Import/Modelica/ElementRedeclarationLowerer.h"
#include "marco/Import/Modelica/EndLowerer.h"
#include "marco/Import/Modelica/EqualityEquationLowerer.h"
#include "marco/Import/Modelica/EquationLowerer.h"
#include "marco/Import/Modelica/EquationSectionLowerer.h"
#include "marco/Import/Modelica/ExpressionLowerer.h"
#include "marco/Import/Modelica/ExtendsClauseLowerer.h"
#include "marco/Import/Modelica/ExternalClauseLowerer.h"
#include "marco/Import/Modelica/ForEquationLowerer.h"
#include "marco/Import/Modelica/ForStatementLowerer.h"
#include "marco/Import/Modelica/IfEquationLowerer.h"
#include "marco/Import/Modelica/IfExpressionLowerer.h"
#include "marco/Import/Modelica/IfStatementLowerer.h"
#include "marco/Import/Modelica/ImportClauseLowerer.h"
#include "marco/Import/Modelica/InheritanceModificationLowerer.h"
#include "marco/Import/Modelica/LoweringContext.h"
#include "marco/Import/Modelica/MemberAccessLowerer.h"
#include "marco/Import/Modelica/ModificationLowerer.h"
#include "marco/Import/Modelica/RangeLowerer.h"
#include "marco/Import/Modelica/ReferencesCollector.h"
#include "marco/Import/Modelica/ReturnStatementLowerer.h"
#include "marco/Import/Modelica/StatementLowerer.h"
#include "marco/Import/Modelica/SubscriptedLowerer.h"
#include "marco/Import/Modelica/TimeLowerer.h"
#include "marco/Import/Modelica/UnaryOperationLowerer.h"
#include "marco/Import/Modelica/WhenEquationLowerer.h"
#include "marco/Import/Modelica/WhenStatementLowerer.h"
#include "marco/Import/Modelica/WhileStatementLowerer.h"
#include "mlir/IR/Diagnostics.h"

using namespace ::marco;
using namespace ::marco::ast::modelica;
using namespace ::marco::import::modelica;
using namespace ::mlir::modelica;

namespace marco::import::modelica {
BridgeInterface::~BridgeInterface() = default;

class Bridge::Impl : public BridgeInterface {
public:
  explicit Impl(mlir::MLIRContext &context);

  ~Impl() override;

  mlir::LogicalResult addFile(const StoredDefinition &file);

  void setLibraries(std::vector<std::string> paths, LibraryLoader loader);

  mlir::LogicalResult lower(mlir::ModuleOp module, llvm::StringRef modelName);

  LoweringContext &getContext() override;

  //===-------------------------------------------------------------------===//
  // Classes and elements
  //===-------------------------------------------------------------------===//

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

  //===-------------------------------------------------------------------===//
  // Modifications
  //===-------------------------------------------------------------------===//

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

  //===-------------------------------------------------------------------===//
  // Equations
  //===-------------------------------------------------------------------===//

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

  //===-------------------------------------------------------------------===//
  // Statements
  //===-------------------------------------------------------------------===//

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

  //===-------------------------------------------------------------------===//
  // Expressions
  //===-------------------------------------------------------------------===//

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

private:
  std::unique_ptr<LoweringContext> context;

  // The lowerers.
  std::unique_ptr<ClassLowerer> classLowerer;
  std::unique_ptr<ElementLowerer> elementLowerer;
  std::unique_ptr<ComponentLowerer> componentLowerer;
  std::unique_ptr<ExtendsClauseLowerer> extendsClauseLowerer;
  std::unique_ptr<ImportClauseLowerer> importClauseLowerer;
  std::unique_ptr<ExternalClauseLowerer> externalClauseLowerer;
  std::unique_ptr<EquationSectionLowerer> equationSectionLowerer;
  std::unique_ptr<AlgorithmSectionLowerer> algorithmSectionLowerer;
  std::unique_ptr<ModificationLowerer> modificationLowerer;
  std::unique_ptr<ElementModificationLowerer> elementModificationLowerer;
  std::unique_ptr<ElementRedeclarationLowerer> elementRedeclarationLowerer;
  std::unique_ptr<InheritanceModificationLowerer>
      inheritanceModificationLowerer;
  std::unique_ptr<EquationLowerer> equationLowerer;
  std::unique_ptr<EqualityEquationLowerer> equalityEquationLowerer;
  std::unique_ptr<CallEquationLowerer> callEquationLowerer;
  std::unique_ptr<ConnectEquationLowerer> connectEquationLowerer;
  std::unique_ptr<IfEquationLowerer> ifEquationLowerer;
  std::unique_ptr<WhenEquationLowerer> whenEquationLowerer;
  std::unique_ptr<ForEquationLowerer> forEquationLowerer;
  std::unique_ptr<StatementLowerer> statementLowerer;
  std::unique_ptr<AssignmentStatementLowerer> assignmentStatementLowerer;
  std::unique_ptr<CallStatementLowerer> callStatementLowerer;
  std::unique_ptr<BreakStatementLowerer> breakStatementLowerer;
  std::unique_ptr<ReturnStatementLowerer> returnStatementLowerer;
  std::unique_ptr<IfStatementLowerer> ifStatementLowerer;
  std::unique_ptr<WhenStatementLowerer> whenStatementLowerer;
  std::unique_ptr<ForStatementLowerer> forStatementLowerer;
  std::unique_ptr<WhileStatementLowerer> whileStatementLowerer;
  std::unique_ptr<ExpressionLowerer> expressionLowerer;
  std::unique_ptr<ConstantLowerer> constantLowerer;
  std::unique_ptr<TimeLowerer> timeLowerer;
  std::unique_ptr<EndLowerer> endLowerer;
  std::unique_ptr<ComponentReferenceLowerer> componentReferenceLowerer;
  std::unique_ptr<UnaryOperationLowerer> unaryOperationLowerer;
  std::unique_ptr<BinaryOperationLowerer> binaryOperationLowerer;
  std::unique_ptr<RangeLowerer> rangeLowerer;
  std::unique_ptr<IfExpressionLowerer> ifExpressionLowerer;
  std::unique_ptr<CallLowerer> callLowerer;
  std::unique_ptr<BuiltinCallLowerer> builtinCallLowerer;
  std::unique_ptr<ArrayConstructorLowerer> arrayConstructorLowerer;
  std::unique_ptr<ArrayConcatenationLowerer> arrayConcatenationLowerer;
  std::unique_ptr<SubscriptedLowerer> subscriptedLowerer;
  std::unique_ptr<MemberAccessLowerer> memberAccessLowerer;
};

Bridge::Impl::Impl(mlir::MLIRContext &context)
    : context(std::make_unique<LoweringContext>(context)) {
  classLowerer = std::make_unique<ClassLowerer>(this);
  elementLowerer = std::make_unique<ElementLowerer>(this);
  componentLowerer = std::make_unique<ComponentLowerer>(this);
  extendsClauseLowerer = std::make_unique<ExtendsClauseLowerer>(this);
  importClauseLowerer = std::make_unique<ImportClauseLowerer>(this);
  externalClauseLowerer = std::make_unique<ExternalClauseLowerer>(this);
  equationSectionLowerer = std::make_unique<EquationSectionLowerer>(this);
  algorithmSectionLowerer = std::make_unique<AlgorithmSectionLowerer>(this);
  modificationLowerer = std::make_unique<ModificationLowerer>(this);
  elementModificationLowerer =
      std::make_unique<ElementModificationLowerer>(this);
  elementRedeclarationLowerer =
      std::make_unique<ElementRedeclarationLowerer>(this);
  inheritanceModificationLowerer =
      std::make_unique<InheritanceModificationLowerer>(this);
  equationLowerer = std::make_unique<EquationLowerer>(this);
  equalityEquationLowerer = std::make_unique<EqualityEquationLowerer>(this);
  callEquationLowerer = std::make_unique<CallEquationLowerer>(this);
  connectEquationLowerer = std::make_unique<ConnectEquationLowerer>(this);
  ifEquationLowerer = std::make_unique<IfEquationLowerer>(this);
  whenEquationLowerer = std::make_unique<WhenEquationLowerer>(this);
  forEquationLowerer = std::make_unique<ForEquationLowerer>(this);
  statementLowerer = std::make_unique<StatementLowerer>(this);
  assignmentStatementLowerer =
      std::make_unique<AssignmentStatementLowerer>(this);
  callStatementLowerer = std::make_unique<CallStatementLowerer>(this);
  breakStatementLowerer = std::make_unique<BreakStatementLowerer>(this);
  returnStatementLowerer = std::make_unique<ReturnStatementLowerer>(this);
  ifStatementLowerer = std::make_unique<IfStatementLowerer>(this);
  whenStatementLowerer = std::make_unique<WhenStatementLowerer>(this);
  forStatementLowerer = std::make_unique<ForStatementLowerer>(this);
  whileStatementLowerer = std::make_unique<WhileStatementLowerer>(this);
  expressionLowerer = std::make_unique<ExpressionLowerer>(this);
  constantLowerer = std::make_unique<ConstantLowerer>(this);
  timeLowerer = std::make_unique<TimeLowerer>(this);
  endLowerer = std::make_unique<EndLowerer>(this);
  componentReferenceLowerer = std::make_unique<ComponentReferenceLowerer>(this);
  unaryOperationLowerer = std::make_unique<UnaryOperationLowerer>(this);
  binaryOperationLowerer = std::make_unique<BinaryOperationLowerer>(this);
  rangeLowerer = std::make_unique<RangeLowerer>(this);
  ifExpressionLowerer = std::make_unique<IfExpressionLowerer>(this);
  callLowerer = std::make_unique<CallLowerer>(this);
  builtinCallLowerer = std::make_unique<BuiltinCallLowerer>(this);
  arrayConstructorLowerer = std::make_unique<ArrayConstructorLowerer>(this);
  arrayConcatenationLowerer = std::make_unique<ArrayConcatenationLowerer>(this);
  subscriptedLowerer = std::make_unique<SubscriptedLowerer>(this);
  memberAccessLowerer = std::make_unique<MemberAccessLowerer>(this);
}

Bridge::Impl::~Impl() = default;

mlir::LogicalResult Bridge::Impl::addFile(const StoredDefinition &file) {
  if (auto missingPackage = context->getClassTree().add(file)) {
    return context->emitError(context->getLocation(file.getLocation()),
                              "the package '" + *missingPackage +
                                  "' of the within-clause is not defined");
  }

  return mlir::success();
}

void Bridge::Impl::setLibraries(std::vector<std::string> paths,
                                LibraryLoader loader) {
  context->getClassTree().setLibraries(std::move(paths), std::move(loader));
}

mlir::LogicalResult Bridge::Impl::lower(mlir::ModuleOp module,
                                        llvm::StringRef modelName) {
  mlir::OpBuilder &builder = context->getBuilder();

  // Errors may also be emitted by the type inference of the operations, so
  // all the errors are observed and then forwarded to the other handlers.
  mlir::ScopedDiagnosticHandler errorObserver(
      builder.getContext(), [&](mlir::Diagnostic &diagnostic) {
        if (diagnostic.getSeverity() == mlir::DiagnosticSeverity::Error) {
          context->recordError();
        }

        return mlir::failure();
      });

  builder.setInsertionPointToEnd(module.getBody());

  for (const ClassDefinition *duplicate :
       context->getClassTree().getDuplicateClasses()) {
    context->emitError(context->getLocation(duplicate->getLocation()),
                       "duplicate declaration of '" +
                           duplicate->getName().str() + "'");
  }

  // Determine the classes of the libraries to be lowered.
  ClassTree &classTree = context->getClassTree();
  ReferencesCollector referencesCollector(classTree);

  for (ClassNode *classNode : classTree.getUserClasses()) {
    referencesCollector.collect(classNode);
  }

  if (!modelName.empty()) {
    Name name;
    llvm::SmallVector<llvm::StringRef> parts;
    modelName.split(parts, '.');

    for (llvm::StringRef part : parts) {
      name.parts.push_back(part.str());
    }

    referencesCollector.collect(name);
  }

  for (const ClassTree::LibraryIssue &issue : classTree.getLibraryIssues()) {
    mlir::emitWarning(context->getLocation(issue.location)) << issue.message;
  }

  if (classTree.hasLibraryErrors()) {
    return mlir::failure();
  }

  for (ClassNode *child : getNodes(classTree.getRoot()->getChildren())) {
    if (!child->isPredefined() && child->getUsage() != ClassUsage::None) {
      lowerClass(child);
    }
  }

  return mlir::failure(context->hasErrors() || classTree.hasLibraryErrors());
}

LoweringContext &Bridge::Impl::getContext() { return *context; }

void Bridge::Impl::lowerClass(ClassNode *classNode) {
  assert(classLowerer != nullptr);
  classLowerer->lowerClass(classNode);
}

mlir::LogicalResult Bridge::Impl::lowerClassDefinition(
    const ast::modelica::ClassDefinition &definition, ClassNode *classNode,
    ClassNode *classScope, const ast::modelica::ElementPrefixes &prefixes,
    bool isEach, const ast::modelica::ConstrainingClause *constraint) {
  assert(classLowerer != nullptr);
  return classLowerer->lowerClassDefinition(definition, classNode, classScope,
                                            prefixes, isEach, constraint);
}

mlir::LogicalResult
Bridge::Impl::lowerElement(const ast::modelica::Node &element,
                           ClassNode *classNode) {
  assert(elementLowerer != nullptr);
  return elementLowerer->lowerElement(element, classNode);
}

mlir::LogicalResult
Bridge::Impl::lower(const ast::modelica::ComponentClause &clause,
                    ClassNode *classNode) {
  assert(componentLowerer != nullptr);
  return componentLowerer->lower(clause, classNode);
}

mlir::LogicalResult Bridge::Impl::lowerComponent(
    const ast::modelica::ComponentClause &clause,
    const ast::modelica::ComponentDeclaration &declaration,
    const ast::modelica::ElementPrefixes &prefixes, bool isEach,
    const Element &element,
    const ast::modelica::ConstrainingClause *constraint) {
  assert(componentLowerer != nullptr);
  return componentLowerer->lowerComponent(clause, declaration, prefixes, isEach,
                                          element, constraint);
}

mlir::LogicalResult
Bridge::Impl::lower(const ast::modelica::ExtendsClause &clause) {
  assert(extendsClauseLowerer != nullptr);
  return extendsClauseLowerer->lower(clause);
}

mlir::LogicalResult
Bridge::Impl::lower(const ast::modelica::ImportClause &clause) {
  assert(importClauseLowerer != nullptr);
  return importClauseLowerer->lower(clause);
}

mlir::LogicalResult
Bridge::Impl::lower(const ast::modelica::ExternalClause &clause) {
  assert(externalClauseLowerer != nullptr);
  return externalClauseLowerer->lower(clause);
}

mlir::LogicalResult
Bridge::Impl::lower(const ast::modelica::EquationSection &section) {
  assert(equationSectionLowerer != nullptr);
  return equationSectionLowerer->lower(section);
}

mlir::LogicalResult
Bridge::Impl::lower(const ast::modelica::AlgorithmSection &section) {
  assert(algorithmSectionLowerer != nullptr);
  return algorithmSectionLowerer->lower(section);
}

mlir::LogicalResult Bridge::Impl::lowerClassModification(
    const ast::modelica::ClassModification &modification,
    mlir::Region &region) {
  assert(modificationLowerer != nullptr);
  return modificationLowerer->lowerClassModification(modification, region);
}

mlir::LogicalResult
Bridge::Impl::lowerModification(const ast::modelica::Modification &modification,
                                mlir::Region &region) {
  assert(modificationLowerer != nullptr);
  return modificationLowerer->lowerModification(modification, region);
}

mlir::LogicalResult
Bridge::Impl::lower(const ast::modelica::Argument &argument) {
  assert(modificationLowerer != nullptr);
  return modificationLowerer->lower(argument);
}

mlir::LogicalResult
Bridge::Impl::lower(const ast::modelica::ElementModification &modification) {
  assert(elementModificationLowerer != nullptr);
  return elementModificationLowerer->lower(modification);
}

mlir::LogicalResult
Bridge::Impl::lower(const ast::modelica::ElementRedeclaration &redeclaration) {
  assert(elementRedeclarationLowerer != nullptr);
  return elementRedeclarationLowerer->lower(redeclaration);
}

mlir::LogicalResult Bridge::Impl::lower(
    const ast::modelica::InheritanceModification &modification) {
  assert(inheritanceModificationLowerer != nullptr);
  return inheritanceModificationLowerer->lower(modification);
}

mlir::LogicalResult
Bridge::Impl::lower(const ast::modelica::Equation &equation) {
  assert(equationLowerer != nullptr);
  return equationLowerer->lower(equation);
}

mlir::LogicalResult
Bridge::Impl::lower(const ast::modelica::EqualityEquation &equation) {
  assert(equalityEquationLowerer != nullptr);
  return equalityEquationLowerer->lower(equation);
}

mlir::LogicalResult
Bridge::Impl::lower(const ast::modelica::CallEquation &equation) {
  assert(callEquationLowerer != nullptr);
  return callEquationLowerer->lower(equation);
}

mlir::LogicalResult
Bridge::Impl::lower(const ast::modelica::ConnectEquation &equation) {
  assert(connectEquationLowerer != nullptr);
  return connectEquationLowerer->lower(equation);
}

mlir::LogicalResult
Bridge::Impl::lower(const ast::modelica::IfEquation &equation) {
  assert(ifEquationLowerer != nullptr);
  return ifEquationLowerer->lower(equation);
}

mlir::LogicalResult
Bridge::Impl::lower(const ast::modelica::WhenEquation &equation) {
  assert(whenEquationLowerer != nullptr);
  return whenEquationLowerer->lower(equation);
}

mlir::LogicalResult
Bridge::Impl::lower(const ast::modelica::ForEquation &equation) {
  assert(forEquationLowerer != nullptr);
  return forEquationLowerer->lower(equation);
}

mlir::LogicalResult
Bridge::Impl::lower(const ast::modelica::Statement &statement) {
  assert(statementLowerer != nullptr);
  return statementLowerer->lower(statement);
}

mlir::LogicalResult
Bridge::Impl::lower(const ast::modelica::AssignmentStatement &statement) {
  assert(assignmentStatementLowerer != nullptr);
  return assignmentStatementLowerer->lower(statement);
}

mlir::LogicalResult Bridge::Impl::lower(
    const ast::modelica::MultipleAssignmentStatement &statement) {
  assert(assignmentStatementLowerer != nullptr);
  return assignmentStatementLowerer->lower(statement);
}

mlir::LogicalResult
Bridge::Impl::lower(const ast::modelica::CallStatement &statement) {
  assert(callStatementLowerer != nullptr);
  return callStatementLowerer->lower(statement);
}

mlir::LogicalResult
Bridge::Impl::lower(const ast::modelica::BreakStatement &statement) {
  assert(breakStatementLowerer != nullptr);
  return breakStatementLowerer->lower(statement);
}

mlir::LogicalResult
Bridge::Impl::lower(const ast::modelica::ReturnStatement &statement) {
  assert(returnStatementLowerer != nullptr);
  return returnStatementLowerer->lower(statement);
}

mlir::LogicalResult
Bridge::Impl::lower(const ast::modelica::IfStatement &statement) {
  assert(ifStatementLowerer != nullptr);
  return ifStatementLowerer->lower(statement);
}

mlir::LogicalResult
Bridge::Impl::lower(const ast::modelica::WhenStatement &statement) {
  assert(whenStatementLowerer != nullptr);
  return whenStatementLowerer->lower(statement);
}

mlir::LogicalResult
Bridge::Impl::lower(const ast::modelica::ForStatement &statement) {
  assert(forStatementLowerer != nullptr);
  return forStatementLowerer->lower(statement);
}

mlir::LogicalResult
Bridge::Impl::lower(const ast::modelica::WhileStatement &statement) {
  assert(whileStatementLowerer != nullptr);
  return whileStatementLowerer->lower(statement);
}

mlir::FailureOr<llvm::SmallVector<mlir::Value>>
Bridge::Impl::lower(const ast::modelica::Expression &expression) {
  assert(expressionLowerer != nullptr);
  return expressionLowerer->lower(expression);
}

mlir::FailureOr<mlir::Value>
Bridge::Impl::lower(const ast::modelica::IntegerLiteral &literal) {
  assert(constantLowerer != nullptr);
  return constantLowerer->lower(literal);
}

mlir::FailureOr<mlir::Value>
Bridge::Impl::lower(const ast::modelica::RealLiteral &literal) {
  assert(constantLowerer != nullptr);
  return constantLowerer->lower(literal);
}

mlir::FailureOr<mlir::Value>
Bridge::Impl::lower(const ast::modelica::StringLiteral &literal) {
  assert(constantLowerer != nullptr);
  return constantLowerer->lower(literal);
}

mlir::FailureOr<mlir::Value>
Bridge::Impl::lower(const ast::modelica::BooleanLiteral &literal) {
  assert(constantLowerer != nullptr);
  return constantLowerer->lower(literal);
}

mlir::FailureOr<mlir::Value>
Bridge::Impl::lower(const ast::modelica::Time &time) {
  assert(timeLowerer != nullptr);
  return timeLowerer->lower(time);
}

mlir::FailureOr<mlir::Value>
Bridge::Impl::lower(const ast::modelica::End &end) {
  assert(endLowerer != nullptr);
  return endLowerer->lower(end);
}

mlir::FailureOr<mlir::Value>
Bridge::Impl::lower(const ast::modelica::ComponentReference &reference) {
  assert(componentReferenceLowerer != nullptr);
  return componentReferenceLowerer->lower(reference);
}

mlir::FailureOr<mlir::Value>
Bridge::Impl::lower(const ast::modelica::UnaryOperation &operation) {
  assert(unaryOperationLowerer != nullptr);
  return unaryOperationLowerer->lower(operation);
}

mlir::FailureOr<mlir::Value>
Bridge::Impl::lower(const ast::modelica::BinaryOperation &operation) {
  assert(binaryOperationLowerer != nullptr);
  return binaryOperationLowerer->lower(operation);
}

mlir::FailureOr<mlir::Value>
Bridge::Impl::lower(const ast::modelica::Range &range) {
  assert(rangeLowerer != nullptr);
  return rangeLowerer->lower(range);
}

mlir::FailureOr<mlir::Value>
Bridge::Impl::lower(const ast::modelica::IfExpression &ifExpression) {
  assert(ifExpressionLowerer != nullptr);
  return ifExpressionLowerer->lower(ifExpression);
}

mlir::FailureOr<llvm::SmallVector<mlir::Value>>
Bridge::Impl::lower(const ast::modelica::Call &call) {
  assert(callLowerer != nullptr);
  return callLowerer->lower(call);
}

mlir::FailureOr<std::optional<mlir::Value>>
Bridge::Impl::lowerOverloadedOperator(llvm::StringRef name,
                                      mlir::ValueRange operands,
                                      mlir::Location location) {
  assert(callLowerer != nullptr);
  return callLowerer->lowerOverloadedOperator(name, operands, location);
}

std::optional<mlir::FailureOr<llvm::SmallVector<mlir::Value>>>
Bridge::Impl::lowerBuiltinCall(const ast::modelica::Call &call) {
  assert(builtinCallLowerer != nullptr);
  return builtinCallLowerer->lowerBuiltinCall(call);
}

mlir::FailureOr<mlir::Value>
Bridge::Impl::lowerArrayFor(const ast::modelica::Call &call) {
  assert(builtinCallLowerer != nullptr);
  return builtinCallLowerer->lowerArrayFor(call);
}

mlir::FailureOr<mlir::Value>
Bridge::Impl::lower(const ast::modelica::ArrayConstructor &constructor) {
  assert(arrayConstructorLowerer != nullptr);
  return arrayConstructorLowerer->lower(constructor);
}

mlir::FailureOr<mlir::Value>
Bridge::Impl::lower(const ast::modelica::ArrayConcatenation &concatenation) {
  assert(arrayConcatenationLowerer != nullptr);
  return arrayConcatenationLowerer->lower(concatenation);
}

mlir::FailureOr<mlir::Value>
Bridge::Impl::lower(const ast::modelica::Subscripted &subscripted) {
  assert(subscriptedLowerer != nullptr);
  return subscriptedLowerer->lower(subscripted);
}

mlir::FailureOr<mlir::Value> Bridge::Impl::lowerSubscripts(
    mlir::Value array,
    ast::modelica::ChildrenRef<ast::modelica::Expression> subscripts,
    mlir::Location location, size_t leadingDims) {
  assert(subscriptedLowerer != nullptr);
  return subscriptedLowerer->lowerSubscripts(array, subscripts, location,
                                             leadingDims);
}

mlir::FailureOr<mlir::Value>
Bridge::Impl::lower(const ast::modelica::MemberAccess &access) {
  assert(memberAccessLowerer != nullptr);
  return memberAccessLowerer->lower(access);
}

mlir::FailureOr<mlir::Value>
Bridge::Impl::lowerMemberAccess(mlir::Value object, llvm::StringRef member,
                                mlir::Location location) {
  assert(memberAccessLowerer != nullptr);
  return memberAccessLowerer->lowerMemberAccess(object, member, location);
}

Bridge::Bridge(mlir::MLIRContext &context)
    : impl(std::make_unique<Impl>(context)) {}

Bridge::~Bridge() = default;

mlir::LogicalResult Bridge::addFile(const StoredDefinition &file) {
  return impl->addFile(file);
}

void Bridge::setLibraries(std::vector<std::string> paths,
                          LibraryLoader loader) {
  impl->setLibraries(std::move(paths), std::move(loader));
}

mlir::LogicalResult Bridge::lower(mlir::ModuleOp module,
                                  llvm::StringRef modelName) {
  return impl->lower(module, modelName);
}
} // namespace marco::import::modelica
