// RUN: marco-opt %s --split-input-file --der-chain-rule | FileCheck %s

// CHECK-LABEL: @rem_der
// CHECK:       bmodelica.algorithm {
// CHECK-NEXT:      %[[x:.*]] = bmodelica.variable.get @x
// CHECK-NEXT:      %[[der_x:.*]] = bmodelica.variable.get @der_x
// CHECK-NEXT:      %[[z:.*]] = bmodelica.variable.get @z
// CHECK-NEXT:      %[[der_z:.*]] = bmodelica.variable.get @der_z
// CHECK-NEXT:      %{{.*}} = bmodelica.rem %[[x]], %[[z]]
// CHECK-NEXT:      %[[div:.*]] = bmodelica.div_trunc %[[x]], %[[z]]
// CHECK-NEXT:      %[[mul:.*]] = bmodelica.mul_ew %[[div]], %[[der_z]]
// CHECK-NEXT:      %[[sub:.*]] = bmodelica.sub_ew %[[der_x]], %[[mul]]
// CHECK-NEXT:      bmodelica.variable.set @y, %[[sub]]
// CHECK-NEXT:  }

bmodelica.function @rem_der {
    bmodelica.variable @x : !bmodelica.variable<!bmodelica.real, input>
    bmodelica.variable @der_x : !bmodelica.variable<!bmodelica.real, input>
    bmodelica.variable @z : !bmodelica.variable<!bmodelica.real, input>
    bmodelica.variable @der_z : !bmodelica.variable<!bmodelica.real, input>
    bmodelica.variable @y : !bmodelica.variable<!bmodelica.real, output>

    bmodelica.algorithm {
        %0 = bmodelica.variable.get @x : !bmodelica.real
        %1 = bmodelica.variable.get @z : !bmodelica.real
        %2 = bmodelica.rem %0, %1 : !bmodelica.real, !bmodelica.real -> !bmodelica.real
        %3 = bmodelica.der %2 : !bmodelica.real -> !bmodelica.real
        bmodelica.variable.set @y, %3 : !bmodelica.real
    }
}
