#ifndef MARCO_IMPORT_BASEMODELICA_SYMBOL_H
#define MARCO_IMPORT_BASEMODELICA_SYMBOL_H

#include "marco/Import/BaseModelica/Reference.h"
#include "llvm/ADT/ScopedHashTable.h"

namespace marco::import::bmodelica {
enum class SymbolType { Variable, VariableBuiltIn, Other };

struct SymbolInfo {
  Reference reference;
  SymbolType type;
};
} // namespace marco::import::bmodelica

#endif // MARCO_IMPORT_BASEMODELICA_SYMBOL_H
