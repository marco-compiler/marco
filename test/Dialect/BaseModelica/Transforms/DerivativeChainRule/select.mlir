// RUN: marco-opt %s --split-input-file --der-chain-rule | FileCheck %s

// CHECK-LABEL: @select_der
// CHECK:       bmodelica.algorithm {
// CHECK-NEXT:      %[[x:.*]] = bmodelica.variable.get @x
// CHECK-NEXT:      %[[der_x:.*]] = bmodelica.variable.get @der_x
// CHECK-NEXT:      %[[z:.*]] = bmodelica.variable.get @z
// CHECK-NEXT:      %[[der_z:.*]] = bmodelica.variable.get @der_z
// CHECK-NEXT:      %[[condition:.*]] = bmodelica.gt %[[x]], %[[z]]
// CHECK-NEXT:      %{{.*}} = bmodelica.select (%[[condition]] : !bmodelica.bool), (%[[x]] : !bmodelica.real), (%[[z]] : !bmodelica.real) -> !bmodelica.real
// CHECK-NEXT:      %[[select:.*]] = bmodelica.select (%[[condition]] : !bmodelica.bool), (%[[der_x]] : !bmodelica.real), (%[[der_z]] : !bmodelica.real) -> !bmodelica.real
// CHECK-NEXT:      bmodelica.variable.set @y, %[[select]]
// CHECK-NEXT:  }

bmodelica.function @select_der {
    bmodelica.variable @x : !bmodelica.variable<!bmodelica.real, input>
    bmodelica.variable @der_x : !bmodelica.variable<!bmodelica.real, input>
    bmodelica.variable @z : !bmodelica.variable<!bmodelica.real, input>
    bmodelica.variable @der_z : !bmodelica.variable<!bmodelica.real, input>
    bmodelica.variable @y : !bmodelica.variable<!bmodelica.real, output>

    bmodelica.algorithm {
        %0 = bmodelica.variable.get @x : !bmodelica.real
        %1 = bmodelica.variable.get @z : !bmodelica.real
        %2 = bmodelica.gt %0, %1 : (!bmodelica.real, !bmodelica.real) -> !bmodelica.bool
        %3 = bmodelica.select (%2 : !bmodelica.bool), (%0 : !bmodelica.real), (%1 : !bmodelica.real) -> !bmodelica.real
        %4 = bmodelica.der %3 : !bmodelica.real -> !bmodelica.real
        bmodelica.variable.set @y, %4 : !bmodelica.real
    }
}
