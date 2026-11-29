// RUN: marco-opt %s --split-input-file --inline-records | FileCheck %s

// CHECK-LABEL: @Test

bmodelica.record @R {
    bmodelica.variable @x : !bmodelica.variable<!bmodelica.real>
    bmodelica.variable @y : !bmodelica.variable<!bmodelica.real>
}

bmodelica.function @Test {
    bmodelica.variable @r1 : !bmodelica.variable<!bmodelica<record @R>>
    bmodelica.variable @r2 : !bmodelica.variable<!bmodelica<record @R>>

    bmodelica.algorithm {
        %0 = bmodelica.variable.get @r1 : !bmodelica<record @R>
        bmodelica.variable.set @r2, %0 : !bmodelica<record @R>
    }

    // CHECK:       bmodelica.algorithm
    // CHECK-DAG:   %[[r1_x:.*]] = bmodelica.variable.get @r1.x
    // CHECK-DAG:   bmodelica.variable.set @r2.x, %[[r1_x]]
    // CHECK-DAG:   %[[r1_y:.*]] = bmodelica.variable.get @r1.y
    // CHECK-DAG:   bmodelica.variable.set @r2.y, %[[r1_y]]
}

// -----

// COM: Element of an array of records.

// CHECK-LABEL: @element

bmodelica.record @R {
    bmodelica.variable @x : !bmodelica.variable<!bmodelica.real>
    bmodelica.variable @y : !bmodelica.variable<!bmodelica.real>
}

bmodelica.function @element {
    bmodelica.variable @r1 : !bmodelica.variable<!bmodelica<record @R>>
    bmodelica.variable @r2 : !bmodelica.variable<3x!bmodelica<record @R>>

    bmodelica.algorithm {
        %0 = bmodelica.variable.get @r1 : !bmodelica<record @R>
        %1 = bmodelica.constant 1 : index
        bmodelica.variable.set @r2[%1 : index], %0 : !bmodelica<record @R>
    }

    // CHECK:       bmodelica.algorithm
    // CHECK-DAG:   %[[index:.*]] = bmodelica.constant 1 : index
    // CHECK-DAG:   %[[r1_x:.*]] = bmodelica.variable.get @r1.x
    // CHECK-DAG:   %[[r2_x:.*]] = bmodelica.variable.get @r2.x
    // CHECK-DAG:   %[[x:.*]] = bmodelica.tensor.insert %[[r1_x]], %[[r2_x]][%[[index]]]
    // CHECK-DAG:   bmodelica.variable.set @r2.x, %[[x]]
    // CHECK-DAG:   %[[r1_y:.*]] = bmodelica.variable.get @r1.y
    // CHECK-DAG:   %[[r2_y:.*]] = bmodelica.variable.get @r2.y
    // CHECK-DAG:   %[[y:.*]] = bmodelica.tensor.insert %[[r1_y]], %[[r2_y]][%[[index]]]
    // CHECK-DAG:   bmodelica.variable.set @r2.y, %[[y]]
}
