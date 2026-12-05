// RUN: marco-opt %s --function-mangling | FileCheck %s

// COM: The derivatives and the inverses, referenced by name, are mangled too.

// CHECK: bmodelica.function @_Mf attributes {derivative = #bmodelica<func_der "_Mdf", 1>, inverse = #bmodelica.inverse<0: _Mfinv(1)>}

bmodelica.function @f attributes {derivative = #bmodelica<func_der "df", 1>, inverse = #bmodelica.inverse<0: finv(1)>} {

}
