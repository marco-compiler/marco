// RUN: marco-opt %s --function-mangling | FileCheck %s

// COM: The derivatives and the inverses, referenced by name, are mangled too.

// CHECK: bmodelica.function @_M.f attributes {derivative = #bmodelica<func_der "_M.df", 1>, inverse = #bmodelica.inverse<0: _M.finv(1)>}

bmodelica.function @f attributes {derivative = #bmodelica<func_der "df", 1>, inverse = #bmodelica.inverse<0: finv(1)>} {

}
