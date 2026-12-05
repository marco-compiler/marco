// RUN: marco-opt %s --split-input-file --cse | FileCheck %s

// COM: Reads can't be merged across assignments.

// CHECK-LABEL: @Assigned
// CHECK:       bmodelica.variable.get @y
// CHECK:       bmodelica.variable.set @y
// CHECK:       bmodelica.variable.get @y

bmodelica.function @Assigned {
    bmodelica.variable @y : !bmodelica.variable<!bmodelica.real, output>

    bmodelica.algorithm {
        %0 = bmodelica.variable.get @y : !bmodelica.real
        %1 = bmodelica.add %0, %0 : !bmodelica.real, !bmodelica.real -> !bmodelica.real
        bmodelica.variable.set @y, %1 : !bmodelica.real
        %2 = bmodelica.variable.get @y : !bmodelica.real
        bmodelica.variable.set @y, %2 : !bmodelica.real
    }
}

// -----

// CHECK-LABEL: @NotAssigned
// CHECK:       bmodelica.variable.get @x
// CHECK-NOT:   bmodelica.variable.get @x
// CHECK:       bmodelica.variable.set @y

bmodelica.function @NotAssigned {
    bmodelica.variable @x : !bmodelica.variable<!bmodelica.real, input>
    bmodelica.variable @y : !bmodelica.variable<!bmodelica.real, output>

    bmodelica.algorithm {
        %0 = bmodelica.variable.get @x : !bmodelica.real
        %1 = bmodelica.variable.get @x : !bmodelica.real
        %2 = bmodelica.add %0, %1 : !bmodelica.real, !bmodelica.real -> !bmodelica.real
        bmodelica.variable.set @y, %2 : !bmodelica.real
    }
}
