add_mlir_dialect_library(MLIRModelica
    Attributes.cpp
    AttrInterfaces.cpp
    ConstantFolding.cpp
    Dialect.cpp
    Enums.cpp
    Ops.cpp
    OpInterfaces.cpp
    OpUtils.cpp
    Properties.cpp
    Types.cpp
    TypeInterfaces.cpp

    DEPENDS
    MLIRModelicaIncGen

    LINK_COMPONENTS
    Core

    LINK_LIBS PUBLIC
    MLIRIR
    MLIRInferTypeOpInterface
    MLIRSideEffectInterfaces
    MLIRSupport
    MLIRTransformUtils)
