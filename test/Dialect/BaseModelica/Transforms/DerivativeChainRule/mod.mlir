// RUN: marco-opt %s --split-input-file --der-chain-rule | FileCheck %s

// CHECK-LABEL: @mod_der
// CHECK:       bmodelica.algorithm {
// CHECK-NEXT:      %[[x:.*]] = bmodelica.variable.get @x
// CHECK-NEXT:      %[[der_x:.*]] = bmodelica.variable.get @der_x
// CHECK-NEXT:      %[[z:.*]] = bmodelica.variable.get @z
// CHECK-NEXT:      %[[der_z:.*]] = bmodelica.variable.get @der_z
// CHECK-NEXT:      %{{.*}} = bmodelica.mod %[[x]], %[[z]]
// CHECK-NEXT:      %[[div:.*]] = bmodelica.div_ew %[[x]], %[[z]]
// CHECK-NEXT:      %[[floor:.*]] = bmodelica.floor %[[div]]
// CHECK-NEXT:      %[[mul:.*]] = bmodelica.mul_ew %[[floor]], %[[der_z]]
// CHECK-NEXT:      %[[sub:.*]] = bmodelica.sub_ew %[[der_x]], %[[mul]]
// CHECK-NEXT:      bmodelica.variable.set @y, %[[sub]]
// CHECK-NEXT:  }

bmodelica.function @mod_der {
    bmodelica.variable @x : !bmodelica.variable<!bmodelica.real, input>
    bmodelica.variable @der_x : !bmodelica.variable<!bmodelica.real, input>
    bmodelica.variable @z : !bmodelica.variable<!bmodelica.real, input>
    bmodelica.variable @der_z : !bmodelica.variable<!bmodelica.real, input>
    bmodelica.variable @y : !bmodelica.variable<!bmodelica.real, output>

    bmodelica.algorithm {
        %0 = bmodelica.variable.get @x : !bmodelica.real
        %1 = bmodelica.variable.get @z : !bmodelica.real
        %2 = bmodelica.mod %0, %1 : !bmodelica.real, !bmodelica.real -> !bmodelica.real
        %3 = bmodelica.der %2 : !bmodelica.real -> !bmodelica.real
        bmodelica.variable.set @y, %3 : !bmodelica.real
    }
}
