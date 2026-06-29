get_property(dialect_libs GLOBAL PROPERTY MLIR_DIALECT_LIBS)

add_mlir_dialect_library(MLIRFMI3Transforms
    AllInterfaces.cpp
    BufferizableOpInterfaceImpl.cpp
    ExportFMI3XML.cpp
    Passes.cpp

    DEPENDS
    MLIRFMI3TransformsIncGen

    LINK_LIBS PUBLIC
    MLIRFMI3
    ${dialect_libs})
