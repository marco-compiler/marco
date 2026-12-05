// RUN: marco-opt %s --single-valued-induction-elimination | FileCheck %s

// COM: The written indices keep the rank of the variable, and are the ones of
// COM: the eliminated values of the inductions. The second value is outside the
// COM: range of the remaining induction, so that the two can't be confused.

// CHECK-LABEL: @Test
// CHECK-DAG:   bmodelica.equation_instance %{{.*}}, indices = {[0,2]}, match = <@x, {[0,0][0,2]}>
// CHECK-DAG:   bmodelica.equation_instance %{{.*}}, indices = {[0,2]}, match = <@x, {[4,4][0,2]}>

bmodelica.model @Test {
    bmodelica.variable @x : !bmodelica.variable<5x3x!bmodelica.real>

    %t0 = bmodelica.equation_template inductions = [%i0, %i1] {
        %0 = bmodelica.variable.get @x : tensor<5x3x!bmodelica.real>
        %1 = bmodelica.tensor.extract %0[%i0, %i1] : tensor<5x3x!bmodelica.real>
        %2 = bmodelica.constant #bmodelica<real 0.0>
        %3 = bmodelica.equation_side %1 : tuple<!bmodelica.real>
        %4 = bmodelica.equation_side %2 : tuple<!bmodelica.real>
        bmodelica.equation_sides %3, %4 : tuple<!bmodelica.real>, tuple<!bmodelica.real>
    }

    bmodelica.dynamic {
        bmodelica.equation_instance %t0, indices = {[0,0][0,2]}, match = <@x, {[0,0][0,2]}>
        bmodelica.equation_instance %t0, indices = {[4,4][0,2]}, match = <@x, {[4,4][0,2]}>
    }
}
