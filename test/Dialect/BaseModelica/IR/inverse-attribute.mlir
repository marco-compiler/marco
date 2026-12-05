// RUN: marco-opt %s | marco-opt | FileCheck %s

// COM: The inverses of a function are listed by the position of the inverted
// COM: argument, followed by the inverse function and the positions of its
// COM: arguments among the inputs and the outputs of the function.

// CHECK: bmodelica.function @f attributes {inverse = #bmodelica.inverse<0: finv(2, 1), 1: P.g(0, 2)>}

bmodelica.function @f attributes {inverse = #bmodelica.inverse<0: finv(2, 1), 1: "P.g"(0, 2)>} {

}
