#ifndef MARCO_DIALECT_FMI3_TRANSFORMS_BUFFERIZABLEOPINTERFACEIMPL_H
#define MARCO_DIALECT_FMI3_TRANSFORMS_BUFFERIZABLEOPINTERFACEIMPL_H

namespace mlir {
class DialectRegistry;

namespace fmi3 {
void registerBufferizableOpInterfaceExternalModels(
    mlir::DialectRegistry &registry);
}
} // namespace mlir

#endif // MARCO_DIALECT_FMI3_TRANSFORMS_BUFFERIZABLEOPINTERFACEIMPL_H
