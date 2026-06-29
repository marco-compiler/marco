add_mlir_dialect_library(MLIRFMI3
    Attributes.cpp
    Dialect.cpp
    Enums.cpp
    Ops.cpp
    Properties.cpp
    Types.cpp

    DEPENDS
    MLIRFMI3IncGen

    LINK_COMPONENTS
    Core

    LINK_LIBS PUBLIC
    MLIRIR
    MLIRFunctionInterfaces
    MLIRSupport
    MLIRModeling)
