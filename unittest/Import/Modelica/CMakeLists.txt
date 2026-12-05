set(SOURCES
    Lowerer.cpp)

set(LLVM_LINK_COMPONENTS
    Core
    Support)

marco_add_unittest(ImportModelicaTest ${SOURCES})

target_link_libraries(ImportModelicaTest
    PRIVATE
    marco::ImportModelica
    marco::ParserModelica)
