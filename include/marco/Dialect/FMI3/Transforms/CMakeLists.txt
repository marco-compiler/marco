set(LLVM_TARGET_DEFINITIONS Passes.td)
mlir_tablegen(Passes.h.inc -gen-pass-decls -name FMI3)
add_public_tablegen_target(MLIRFMI3TransformsIncGen)

add_mlir_doc(Passes FMI3Passes Dialects/ -gen-pass-doc)
