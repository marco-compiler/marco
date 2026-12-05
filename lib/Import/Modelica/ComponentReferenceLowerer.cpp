#include "marco/Import/Modelica/ComponentReferenceLowerer.h"

using namespace ::marco;
using namespace ::marco::ast::modelica;
using namespace ::marco::import::modelica;
using namespace ::mlir::modelica;

namespace marco::import::modelica {
ComponentReferenceLowerer::ComponentReferenceLowerer(BridgeInterface *bridge)
    : Lowerer(bridge) {}

mlir::FailureOr<mlir::Value>
ComponentReferenceLowerer::lower(const ComponentReference &reference) {
  mlir::Location location = loc(reference);
  llvm::ArrayRef<ComponentReference::Part> parts = reference.getParts();
  mlir::Value value;
  size_t index = 0;

  // The subscripts of a part apply to the dimensions of the part, which follow
  // the ones of the enclosing arrays of objects that are not subscripted.
  auto applySubscripts = [&](const ComponentReference::Part &part,
                             size_t leadingDims = 0) -> mlir::LogicalResult {
    if (part.subscripts.empty()) {
      return mlir::success();
    }

    auto subscripted = lowerSubscripts(value, part.subscripts,
                                       loc(part.location), leadingDims);

    if (mlir::failed(subscripted)) {
      return mlir::failure();
    }

    value = *subscripted;
    return mlir::success();
  };

  if (!reference.isGlobal()) {
    value = lookupIterator(parts[0].name);
  }

  if (value) {
    if (mlir::failed(applySubscripts(parts[0]))) {
      return mlir::failure();
    }

    index = 1;
  } else {
    std::optional<Element> element =
        reference.isGlobal() ? getClassTree().lookupMember(
                                   getClassTree().getRoot(), parts[0].name)
                             : getClassTree().lookup(getScope(), parts[0].name);

    if (!element) {
      return emitError(location, "unknown name '" + parts[0].name + "'" +
                                     getNameSuggestion(parts[0].name, true));
    }

    if (element->isComponent()) {
      auto type = getComponentType(*element);

      if (mlir::failed(type)) {
        return mlir::failure();
      }

      value = builder().create<RefOp>(location, *type, parts[0].name);

      if (mlir::failed(applySubscripts(parts[0]))) {
        return mlir::failure();
      }

      index = 1;
    } else {
      // The name starts with a class: look up the
      // following parts among the elements of the classes, until a component
      // or an enumeration literal is found.
      ClassNode *classNode = element->classNode;
      index = 1;

      while (!value) {
        if (!parts[index - 1].subscripts.empty()) {
          return emitError(location, "classes can't be subscripted");
        }

        if (index == parts.size()) {
          return lowerTypeAsRange(classNode, location);
        }

        llvm::StringRef name = parts[index].name;
        ClassNode *enumeration = followAliases(classNode);

        if (enumeration && enumeration->isEnumeration()) {
          auto literals = enumeration->getEnumerationLiterals();
          auto it = llvm::find(literals, name);

          if (it == literals.end()) {
            return emitError(location, "unknown literal '" + name +
                                           "' of enumeration '" +
                                           enumeration->getPathString() + "'");
          }

          auto type = getClassType(enumeration, location);

          if (mlir::failed(type)) {
            return mlir::failure();
          }

          value = builder().create<ConstantOp>(
              location,
              EnumLiteralAttr::get(builder().getContext(), *type, name,
                                   std::distance(literals.begin(), it) + 1));

          ++index;
          break;
        }

        auto member = getClassTree().lookupMember(classNode, name);

        if (!member) {
          return emitError(location, "unknown element '" + name +
                                         "' of class '" +
                                         classNode->getPathString() + "'");
        }

        if (member->isClass()) {
          classNode = member->classNode;
          ++index;
          continue;
        }

        auto type = getComponentType(*member);

        if (mlir::failed(type)) {
          return mlir::failure();
        }

        Name path;
        path.global = reference.isGlobal();

        for (size_t i = 0; i <= index; ++i) {
          path.parts.push_back(parts[i].name);
        }

        value = builder().create<RefOp>(location, *type, getSymbolRef(path));

        if (mlir::failed(applySubscripts(parts[index]))) {
          return mlir::failure();
        }

        ++index;
      }
    }
  }

  for (; index < parts.size(); ++index) {
    size_t leadingDims = getShape(value.getType()).size();
    auto member = lowerMemberAccess(value, parts[index].name, location);

    if (mlir::failed(member)) {
      return mlir::failure();
    }

    value = *member;

    if (mlir::failed(applySubscripts(parts[index], leadingDims))) {
      return mlir::failure();
    }
  }

  return value;
}

mlir::FailureOr<mlir::Value>
ComponentReferenceLowerer::lowerTypeAsRange(ClassNode *classNode,
                                            mlir::Location location) {
  mlir::MLIRContext *context = builder().getContext();
  ClassNode *base = followAliases(classNode);

  if (base && base->getPredefined() == PredefinedClass::Boolean) {
    auto type = mlir::RankedTensorType::get({2}, BooleanType::get(context));

    auto value = ArrayValueAttr::get(
        context, type,
        {BooleanAttr::get(context, false), BooleanAttr::get(context, true)});

    return builder().create<ConstantOp>(location, value).getResult();
  }

  if (base && base->isEnumeration() &&
      !base->getEnumerationLiterals().empty()) {
    auto enumType = getClassType(base, location);

    if (mlir::failed(enumType)) {
      return mlir::failure();
    }

    llvm::SmallVector<mlir::Attribute> literals;

    for (auto [index, literal] :
         llvm::enumerate(base->getEnumerationLiterals())) {
      literals.push_back(EnumLiteralAttr::get(context, *enumType, literal,
                                              static_cast<int64_t>(index) + 1));
    }

    auto type = mlir::RankedTensorType::get(
        {static_cast<int64_t>(literals.size())}, *enumType);

    return builder()
        .create<ConstantOp>(location,
                            ArrayValueAttr::get(context, type, literals))
        .getResult();
  }

  return emitError(location, "'" + classNode->getPathString() +
                                 "' is a class, not a value");
}
} // namespace marco::import::modelica
