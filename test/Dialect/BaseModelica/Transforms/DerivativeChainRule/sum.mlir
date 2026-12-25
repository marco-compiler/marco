// RUN: marco-opt %s --split-input-file --der-chain-rule | FileCheck %s

// CHECK-LABEL: @sum_der
// CHECK:       bmodelica.algorithm {
// CHECK-NEXT:      %[[der_x:.*]] = bmodelica.variable.get @der_x
// CHECK-NEXT:      %[[sum:.*]] = bmodelica.sum %[[der_x]]
// CHECK-NEXT:      bmodelica.variable.set @y, %[[sum]]
// CHECK-NEXT:  }

bmodelica.function @sum_der {
    bmodelica.variable @x : !bmodelica.variable<3x!bmodelica.real, input>
    bmodelica.variable @der_x : !bmodelica.variable<3x!bmodelica.real, input>
    bmodelica.variable @y : !bmodelica.variable<!bmodelica.real, output>

    bmodelica.algorithm {
        %0 = bmodelica.variable.get @x : tensor<3x!bmodelica.real>
        %1 = bmodelica.sum %0 : tensor<3x!bmodelica.real> -> !bmodelica.real
        %2 = bmodelica.der %1 : !bmodelica.real -> !bmodelica.real
        bmodelica.variable.set @y, %2 : !bmodelica.real
    }
}
