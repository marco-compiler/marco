#include "marco/Import/Modelica/MemberAccessLowerer.h"

using namespace ::marco;
using namespace ::marco::ast::modelica;
using namespace ::marco::import::modelica;
using namespace ::mlir::modelica;

namespace marco::import::modelica {
MemberAccessLowerer::MemberAccessLowerer(BridgeInterface *bridge)
    : Lowerer(bridge) {}

mlir::FailureOr<mlir::Value>
MemberAccessLowerer::lower(const MemberAccess &access) {
  mlir::Location location = loc(access);

  auto base = lowerExpression(*access.getBase());

  if (mlir::failed(base)) {
    return mlir::failure();
  }

  return lowerMemberAccess(*base, access.getMember(), location);
}

mlir::FailureOr<mlir::Value> MemberAccessLowerer::lowerMemberAccess(
    mlir::Value object, llvm::StringRef member, mlir::Location location) {
  ClassNode *classNode = getObjectClass(object.getType());

  if (!classNode) {
    return emitError(location, "member '" + member +
                                   "' accessed on a value that is not an "
                                   "object");
  }

  auto element = getClassTree().lookupMember(classNode, member);

  if (!element || !element->isComponent()) {
    llvm::SmallVector<Element> components;
    getClassTree().collectComponents(classNode, components);

    llvm::SmallVector<std::string> candidates;

    for (const Element &component : components) {
      candidates.push_back(component.declaration->getName().str());
    }

    return emitError(location, "unknown component '" + member + "' of class '" +
                                   classNode->getPathString() + "'" +
                                   getSuggestion(member, candidates));
  }

  auto memberType = getComponentType(*element);

  if (mlir::failed(memberType)) {
    return mlir::failure();
  }

  // Slice operation on arrays of objects.
  llvm::SmallVector<int64_t> shape(getShape(object.getType()));
  llvm::append_range(shape, getShape(*memberType));

  mlir::Type type =
      getValueType(shape, mlir::getElementTypeOrSelf(*memberType));

  return builder()
      .create<MemberOp>(
          location, type, object,
          mlir::FlatSymbolRefAttr::get(builder().getContext(), member))
      .getResult();
}
} // namespace marco::import::modelica
