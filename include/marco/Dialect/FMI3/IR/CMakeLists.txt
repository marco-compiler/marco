set(LLVM_TARGET_DEFINITIONS Attributes.td)
mlir_tablegen(Attributes.h.inc -gen-attrdef-decls)
mlir_tablegen(Attributes.cpp.inc -gen-attrdef-defs)
add_public_tablegen_target(MLIRFMI3AttributesIncGen)

set(LLVM_TARGET_DEFINITIONS Enums.td)
mlir_tablegen(Enums.h.inc -gen-enum-decls)
mlir_tablegen(Enums.cpp.inc -gen-enum-defs)
add_public_tablegen_target(MLIRFMI3EnumsIncGen)

set(LLVM_TARGET_DEFINITIONS Ops.td)
mlir_tablegen(Ops.h.inc -gen-op-decls)
mlir_tablegen(Ops.cpp.inc -gen-op-defs)
add_public_tablegen_target(MLIRFMI3OpsIncGen)

set(LLVM_TARGET_DEFINITIONS Types.td)
mlir_tablegen(Types.h.inc -gen-typedef-decls -typedefs-dialect=fmi3)
mlir_tablegen(Types.cpp.inc -gen-typedef-defs -typedefs-dialect=fmi3)
add_public_tablegen_target(MLIRFMI3TypesIncGen)

set(LLVM_TARGET_DEFINITIONS Dialect.td)
mlir_tablegen(Dialect.h.inc -gen-dialect-decls -dialect=fmi3)
mlir_tablegen(Dialect.cpp.inc -gen-dialect-defs -dialect=fmi3)
add_public_tablegen_target(MLIRFMI3IncGen)

add_dependencies(MLIRFMI3IncGen MLIRFMI3AttributesIncGen)
add_dependencies(MLIRFMI3IncGen MLIRFMI3TypesIncGen)
add_dependencies(MLIRFMI3IncGen MLIRFMI3OpsIncGen)

add_mlir_doc(Dialect FMI3 Dialects/ -gen-dialect-doc)
add_mlir_doc(Attributes FMI3Attributes Dialects/ -gen-attrdef-doc)
add_mlir_doc(Ops FMI3Ops Dialects/ -gen-op-doc)
