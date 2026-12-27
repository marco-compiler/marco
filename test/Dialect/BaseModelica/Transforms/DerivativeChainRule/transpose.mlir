// RUN: marco-opt %s --split-input-file --der-chain-rule | FileCheck %s

// CHECK-LABEL: @transpose_der
// CHECK:       bmodelica.algorithm {
// CHECK-NEXT:      %[[der_x:.*]] = bmodelica.variable.get @der_x
// CHECK-NEXT:      %[[transpose:.*]] = bmodelica.transpose %[[der_x]]
// CHECK-NEXT:      bmodelica.variable.set @y, %[[transpose]]
// CHECK-NEXT:  }

bmodelica.function @transpose_der {
    bmodelica.variable @x : !bmodelica.variable<2x3x!bmodelica.real, input>
    bmodelica.variable @der_x : !bmodelica.variable<2x3x!bmodelica.real, input>
    bmodelica.variable @y : !bmodelica.variable<3x2x!bmodelica.real, output>

    bmodelica.algorithm {
        %0 = bmodelica.variable.get @x : tensor<2x3x!bmodelica.real>
        %1 = bmodelica.transpose %0 : tensor<2x3x!bmodelica.real> -> tensor<3x2x!bmodelica.real>
        %2 = bmodelica.der %1 : tensor<3x2x!bmodelica.real> -> tensor<3x2x!bmodelica.real>
        bmodelica.variable.set @y, %2 : tensor<3x2x!bmodelica.real>
    }
}
