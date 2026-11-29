#include "marco/Codegen/Lowering/Modelica/ComponentLowerer.h"
#include "llvm/ADT/ScopeExit.h"

using namespace ::marco;
using namespace ::marco::ast::modelica;
using namespace ::marco::codegen::lowering::modelica;
using namespace ::mlir::modelica;

namespace marco::codegen::lowering::modelica {
ComponentLowerer::ComponentLowerer(BridgeInterface *bridge) : Lowerer(bridge) {}

void ComponentLowerer::setElementPrefixes(ComponentOp op,
                                          const ElementPrefixes &prefixes,
                                          bool isEach) {
  op.setAccess(prefixes.isProtected ? Access::Protected : Access::Public);
  op.setRedeclare(prefixes.isRedeclare);
  op.setEach(isEach);
  op.setFinal(prefixes.isFinal);
  op.setInner(prefixes.isInner);
  op.setOuter(prefixes.isOuter);
  op.setReplaceable(prefixes.isReplaceable);
}

mlir::LogicalResult ComponentLowerer::lower(const ComponentClause &clause,
                                            ClassNode *classNode) {
  bool failed = false;

  for (const Child<ComponentDeclaration> &declaration :
       clause.getDeclarations()) {
    Element component =
        classNode->getComponents().lookup(declaration->getName());

    if (component.declaration != declaration.get()) {
      return emitError(loc(*declaration), "duplicate declaration of '" +
                                              declaration->getName() + "'");
    }

    if (mlir::failed(lowerComponent(clause, *declaration, clause.getPrefixes(),
                                    false, component,
                                    clause.getConstrainingClause()))) {
      failed = true;
    }
  }

  return mlir::failure(failed);
}

mlir::LogicalResult ComponentLowerer::lowerComponent(
    const ComponentClause &clause, const ComponentDeclaration &declaration,
    const ElementPrefixes &prefixes, bool isEach, const Element &element,
    const ConstrainingClause *constraint) {
  mlir::Location location = loc(declaration);
  auto type = getComponentType(element);

  if (mlir::failed(type)) {
    return mlir::failure();
  }

  auto componentOp = builder().create<ComponentOp>(
      location, declaration.getName(), getSymbolRef(clause.getTypeSpecifier()),
      *type);

  setElementPrefixes(componentOp, prefixes, isEach);

  const TypePrefix &typePrefix = clause.getTypePrefix();

  if (typePrefix.connectorKind == ast::modelica::ConnectorKind::Flow) {
    componentOp.setConnectorKind(mlir::modelica::ConnectorKind::flow);
  } else if (typePrefix.connectorKind == ast::modelica::ConnectorKind::Stream) {
    componentOp.setConnectorKind(mlir::modelica::ConnectorKind::stream);
  }

  if (typePrefix.variability == ast::modelica::Variability::Discrete) {
    componentOp.setVariability(mlir::modelica::Variability::discrete);
  } else if (typePrefix.variability == ast::modelica::Variability::Parameter) {
    componentOp.setVariability(mlir::modelica::Variability::parameter);
  } else if (typePrefix.variability == ast::modelica::Variability::Constant) {
    componentOp.setVariability(mlir::modelica::Variability::constant);
  }

  if (typePrefix.causality == ast::modelica::Causality::Input) {
    componentOp.setCausality(mlir::modelica::Causality::input);
  } else if (typePrefix.causality == ast::modelica::Causality::Output) {
    componentOp.setCausality(mlir::modelica::Causality::output);
  }

  if (!declaration.getDescription().text.empty()) {
    componentOp.setDescriptionAttr(
        builder().getStringAttr(declaration.getDescription().text));
  }

  if (auto annotation =
          getAnnotation(declaration.getDescription().annotation.get())) {
    componentOp.setAnnotationAttr(annotation);
  }

  // The component is erased if the lowering of one of its regions fails.
  auto eraseComponent = llvm::make_scope_exit([&]() { componentOp.erase(); });

  if (const Modification *modification = declaration.getModification()) {
    if (mlir::failed(lowerModification(*modification,
                                       componentOp.getModificationRegion()))) {
      return mlir::failure();
    }
  }

  // The dimensions of the declaration precede the ones of the type
  // specifier.
  llvm::SmallVector<const Expression *> subscripts;

  for (const Child<Expression> &subscript : declaration.getSubscripts()) {
    subscripts.push_back(subscript.get());
  }

  for (const Child<Expression> &subscript : clause.getSubscripts()) {
    subscripts.push_back(subscript.get());
  }

  if (!subscripts.empty()) {
    llvm::SmallVector<mlir::Attribute> dimensions;

    if (mlir::failed(lowerDimensions(subscripts, dimensions,
                                     componentOp.getDimensionsRegion(),
                                     location))) {
      return mlir::failure();
    }

    componentOp.setDimensionsAttr(builder().getArrayAttr(dimensions));
  }

  if (const Expression *condition = declaration.getCondition()) {
    {
      mlir::OpBuilder::InsertionGuard guard(builder());
      builder().setInsertionPointToStart(
          &componentOp.getConditionRegion().emplaceBlock());
      auto value = lowerExpression(*condition);

      if (mlir::failed(value)) {
        return mlir::failure();
      }

      builder().create<YieldOp>(location, *value);
    }
  }

  if (constraint) {
    componentOp.setConstrainingClassAttr(
        getSymbolRef(constraint->getTypeSpecifier()));

    if (const ClassModification *modification =
            constraint->getClassModification()) {
      if (mlir::failed(lowerClassModification(
              *modification, componentOp.getConstraintRegion()))) {
        return mlir::failure();
      }
    }
  }

  eraseComponent.release();
  return mlir::success();
}
} // namespace marco::codegen::lowering::modelica
