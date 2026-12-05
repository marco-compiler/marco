#include "marco/Import/Modelica/LoweringContext.h"
#include "marco/Dialect/Modelica/IR/Dialect.h"

using namespace ::marco;
using namespace ::marco::ast::modelica;
using namespace ::marco::import::modelica;
using namespace ::mlir::modelica;

namespace marco::import::modelica {
LoweringContext::LoweringContext(mlir::MLIRContext &context)
    : builder(&context) {
  context.loadDialect<ModelicaDialect>();
}

mlir::OpBuilder &LoweringContext::getBuilder() { return builder; }

ClassTree &LoweringContext::getClassTree() { return classTree; }

ClassNode *LoweringContext::getScope() const { return scope; }

void LoweringContext::setScope(ClassNode *newScope) { scope = newScope; }

mlir::Location LoweringContext::getLocation(const SourceRange &range) {
  if (!range.begin.file) {
    return builder.getUnknownLoc();
  }

  return mlir::FileLineColLoc::get(builder.getContext(),
                                   range.begin.file->getFileName(),
                                   static_cast<unsigned>(range.begin.line),
                                   static_cast<unsigned>(range.begin.column));
}

mlir::LogicalResult LoweringContext::emitError(mlir::Location location,
                                               const llvm::Twine &message) {
  recordError();
  mlir::emitError(location) << message;
  return mlir::failure();
}

void LoweringContext::pushIterator(llvm::StringRef name, mlir::Value value) {
  iterators.emplace_back(name.str(), value);
}

void LoweringContext::popIterator() { iterators.pop_back(); }

mlir::Value LoweringContext::lookupIterator(llvm::StringRef name) const {
  for (const auto &iterator : llvm::reverse(iterators)) {
    if (iterator.first == name) {
      return iterator.second;
    }
  }

  return nullptr;
}

llvm::SmallVector<llvm::StringRef> LoweringContext::getIteratorNames() const {
  llvm::SmallVector<llvm::StringRef> names;

  for (const auto &iterator : iterators) {
    names.push_back(iterator.first);
  }

  return names;
}

void LoweringContext::recordError() { hadErrors = true; }

bool LoweringContext::hasErrors() const { return hadErrors; }

void LoweringContext::pushSubscriptedArray(mlir::Value array,
                                           unsigned dimension) {
  subscriptedArrays.emplace_back(array, dimension);
}

void LoweringContext::popSubscriptedArray() { subscriptedArrays.pop_back(); }

std::optional<std::pair<mlir::Value, unsigned>>
LoweringContext::getSubscriptedArray() const {
  if (subscriptedArrays.empty()) {
    return std::nullopt;
  }

  return subscriptedArrays.back();
}

TypeCache &LoweringContext::getTypeCache() { return typeCache; }
} // namespace marco::import::modelica
