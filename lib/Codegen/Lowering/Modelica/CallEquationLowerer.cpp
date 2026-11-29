#include "marco/Codegen/Lowering/Modelica/CallEquationLowerer.h"
#include "llvm/ADT/ScopeExit.h"
#include "llvm/ADT/StringSwitch.h"

using namespace ::marco;
using namespace ::marco::ast::modelica;
using namespace ::marco::codegen::lowering::modelica;
using namespace ::mlir::modelica;

namespace marco::codegen::lowering::modelica {
CallEquationLowerer::CallEquationLowerer(BridgeInterface *bridge)
    : Lowerer(bridge) {}

mlir::LogicalResult CallEquationLowerer::lower(const CallEquation &equation) {
  const Call &call = *equation.getCall();

  switch (getProceduralBuiltin(call)) {
  case ProceduralBuiltin::Assert:
    return lowerProcedural<AssertOp>(call, {"condition", "message", "level"},
                                     2);
  case ProceduralBuiltin::Terminate:
    return lowerProcedural<TerminateOp>(call, {"message"}, 1);
  case ProceduralBuiltin::Reinit:
    return lowerProcedural<ReinitOp>(call, {"x", "expr"}, 2);
  case ProceduralBuiltin::ConnectionsBranch:
    return lowerProcedural<ConnectionsBranchOp>(call, {"a", "b"}, 2);
  case ProceduralBuiltin::ConnectionsRoot:
    return lowerProcedural<ConnectionsRootOp>(call, {"a"}, 1);
  case ProceduralBuiltin::ConnectionsPotentialRoot:
    return lowerProcedural<ConnectionsPotentialRootOp>(call, {"a", "priority"},
                                                       1);
  case ProceduralBuiltin::ConnectionsUniqueRoot:
    return lowerProcedural<ConnectionsUniqueRootOp>(call, {"a", "message"}, 2);
  case ProceduralBuiltin::None:
    break;
  }

  if (!call.getIterators().empty()) {
    return emitError(loc(call), "iterators are not allowed in procedure calls");
  }

  mlir::Location location = loc(call);
  auto op = createOp<CallEquationOp>(location, 1);
  op.setCalleeAttr(getSymbolRef(call.getCallee()->getName()));

  llvm::SmallVector<const Expression *> arguments;
  llvm::SmallVector<llvm::StringRef> argNames;

  for (const Child<Expression> &argument : call.getArguments()) {
    arguments.push_back(argument.get());
  }

  for (const Child<NamedArgument> &argument : call.getNamedArguments()) {
    arguments.push_back(argument->getValue());
    argNames.push_back(argument->getName());
  }

  if (!argNames.empty()) {
    op.setArgNamesAttr(builder().getStrArrayAttr(argNames));
  }

  // The call is erased if the lowering of its arguments fails.
  auto eraseOnFailure = llvm::make_scope_exit([&]() { op.erase(); });

  {
    mlir::OpBuilder::InsertionGuard guard(builder());
    builder().setInsertionPointToStart(&op.getBodyRegion().emplaceBlock());
    llvm::SmallVector<mlir::Value> values;

    for (const Expression *expression : arguments) {
      auto value = lowerExpression(*expression);

      if (mlir::failed(value)) {
        return mlir::failure();
      }

      values.push_back(*value);
    }

    builder().create<YieldOp>(location, values);
  }

  eraseOnFailure.release();
  return mlir::success();
}

CallEquationLowerer::ProceduralBuiltin
CallEquationLowerer::getProceduralBuiltin(const Call &call) {
  Name name = call.getCallee()->getName();

  if (name.global) {
    return ProceduralBuiltin::None;
  }

  if (name.parts.size() == 1) {
    if (getClassTree().lookup(getScope(), name.parts[0])) {
      return ProceduralBuiltin::None;
    }

    return llvm::StringSwitch<ProceduralBuiltin>(name.parts[0])
        .Case("assert", ProceduralBuiltin::Assert)
        .Case("terminate", ProceduralBuiltin::Terminate)
        .Case("reinit", ProceduralBuiltin::Reinit)
        .Default(ProceduralBuiltin::None);
  }

  if (name.parts.size() == 2) {
    auto element = getClassTree().lookup(getScope(), name.parts[0]);

    if (!element || !element->isClass() ||
        element->classNode->getPredefined() != PredefinedClass::Connections) {
      return ProceduralBuiltin::None;
    }

    return llvm::StringSwitch<ProceduralBuiltin>(name.parts[1])
        .Case("branch", ProceduralBuiltin::ConnectionsBranch)
        .Case("root", ProceduralBuiltin::ConnectionsRoot)
        .Case("potentialRoot", ProceduralBuiltin::ConnectionsPotentialRoot)
        .Case("uniqueRoot", ProceduralBuiltin::ConnectionsUniqueRoot)
        .Default(ProceduralBuiltin::None);
  }

  return ProceduralBuiltin::None;
}

template <typename Op>
mlir::LogicalResult
CallEquationLowerer::lowerProcedural(const Call &call,
                                     llvm::ArrayRef<llvm::StringRef> parameters,
                                     size_t minArguments) {
  auto arguments = getBuiltinArguments(call, parameters, minArguments);

  if (mlir::failed(arguments)) {
    return mlir::failure();
  }

  mlir::Location location = loc(call);

  if (llvm::is_contained(*arguments, nullptr)) {
    return emitError(location, "missing arguments");
  }

  auto op = createOp<Op>(location, 1);

  // The operation is erased if the lowering of its arguments fails.
  auto eraseOnFailure = llvm::make_scope_exit([&]() { op.erase(); });

  {
    mlir::OpBuilder::InsertionGuard guard(builder());
    builder().setInsertionPointToStart(&op.getBodyRegion().emplaceBlock());
    llvm::SmallVector<mlir::Value> values;

    for (const Expression *expression : *arguments) {
      auto value = lowerExpression(*expression);

      if (mlir::failed(value)) {
        return mlir::failure();
      }

      values.push_back(*value);
    }

    builder().create<YieldOp>(location, values);
  }

  eraseOnFailure.release();
  return mlir::success();
}
} // namespace marco::codegen::lowering::modelica
