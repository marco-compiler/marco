#ifndef MARCO_DIALECT_BASEMODELICA_TRANSFORMS_REDUCTIONOPINTERFACEIMPL_H
#define MARCO_DIALECT_BASEMODELICA_TRANSFORMS_REDUCTIONOPINTERFACEIMPL_H

namespace mlir {
class DialectRegistry;

namespace bmodelica {
void registerReductionOpInterfaceExternalModels(
    mlir::DialectRegistry &registry);
}
} // namespace mlir

#endif // MARCO_DIALECT_BASEMODELICA_TRANSFORMS_REDUCTIONOPINTERFACEIMPL_H
