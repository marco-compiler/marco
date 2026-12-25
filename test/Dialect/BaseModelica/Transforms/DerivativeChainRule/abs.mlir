// RUN: marco-opt %s --split-input-file --der-chain-rule | FileCheck %s

// CHECK-LABEL: @abs_der
// CHECK:       bmodelica.algorithm {
// CHECK-NEXT:      %[[x:.*]] = bmodelica.variable.get @x
// CHECK-NEXT:      %[[der_x:.*]] = bmodelica.variable.get @der_x
// CHECK-NEXT:      %[[sign:.*]] = bmodelica.sign %[[x]] : !bmodelica.real -> !bmodelica.real
// CHECK-NEXT:      %[[mul:.*]] = bmodelica.mul_ew %[[sign]], %[[der_x]]
// CHECK-NEXT:      bmodelica.variable.set @y, %[[mul]]
// CHECK-NEXT:  }

bmodelica.function @abs_der {
    bmodelica.variable @x : !bmodelica.variable<!bmodelica.real, input>
    bmodelica.variable @der_x : !bmodelica.variable<!bmodelica.real, input>
    bmodelica.variable @y : !bmodelica.variable<!bmodelica.real, output>

    bmodelica.algorithm {
        %0 = bmodelica.variable.get @x : !bmodelica.real
        %1 = bmodelica.abs %0 : !bmodelica.real -> !bmodelica.real
        %2 = bmodelica.der %1 : !bmodelica.real -> !bmodelica.real
        bmodelica.variable.set @y, %2 : !bmodelica.real
    }
}
