// RUN: marco-opt %s --match | FileCheck %s

// COM: x[0] + x[2] + x[5] = 0
// COM: for i in 2:4
// COM:   x[i - 2] + x[i - 1] = 0
// COM: for i in 2:4
// COM:   x[i - 2] + x[i - 1] + x[i + 2] = 0

// COM: The first loop is matched through a single access only when the
// COM: equations are visited again after the split matches are merged.

bmodelica.model @Test {
    bmodelica.variable @x : !bmodelica.variable<7x!bmodelica.real>

    // COM: x[0] + x[2] + x[5] = 0
    %t0 = bmodelica.equation_template inductions = [] attributes {id = "t0"} {
        %0 = bmodelica.variable.get @x : tensor<7x!bmodelica.real>
        %1 = bmodelica.constant 0 : index
        %2 = bmodelica.constant 2 : index
        %3 = bmodelica.constant 5 : index
        %4 = bmodelica.tensor.extract %0[%1] : tensor<7x!bmodelica.real>
        %5 = bmodelica.tensor.extract %0[%2] : tensor<7x!bmodelica.real>
        %6 = bmodelica.tensor.extract %0[%3] : tensor<7x!bmodelica.real>
        %7 = bmodelica.add %4, %5 : !bmodelica.real, !bmodelica.real -> !bmodelica.real
        %8 = bmodelica.add %7, %6 : !bmodelica.real, !bmodelica.real -> !bmodelica.real
        %9 = bmodelica.constant #bmodelica<real 0.0>
        %10 = bmodelica.equation_side %8 : tuple<!bmodelica.real>
        %11 = bmodelica.equation_side %9 : tuple<!bmodelica.real>
        bmodelica.equation_sides %10, %11 : tuple<!bmodelica.real>, tuple<!bmodelica.real>
    }

    // CHECK-DAG: %[[t0:.*]] = bmodelica.equation_template inductions = [] attributes {id = "t0"}

    // COM: x[i - 2] + x[i - 1] = 0
    %t1 = bmodelica.equation_template inductions = [%i0] attributes {id = "t1"} {
        %0 = bmodelica.variable.get @x : tensor<7x!bmodelica.real>
        %1 = bmodelica.constant 2 : index
        %2 = bmodelica.constant 1 : index
        %3 = bmodelica.sub %i0, %1 : index, index -> index
        %4 = bmodelica.sub %i0, %2 : index, index -> index
        %5 = bmodelica.tensor.extract %0[%3] : tensor<7x!bmodelica.real>
        %6 = bmodelica.tensor.extract %0[%4] : tensor<7x!bmodelica.real>
        %7 = bmodelica.add %5, %6 : !bmodelica.real, !bmodelica.real -> !bmodelica.real
        %8 = bmodelica.constant #bmodelica<real 0.0>
        %9 = bmodelica.equation_side %7 : tuple<!bmodelica.real>
        %10 = bmodelica.equation_side %8 : tuple<!bmodelica.real>
        bmodelica.equation_sides %9, %10 : tuple<!bmodelica.real>, tuple<!bmodelica.real>
    }

    // CHECK-DAG: %[[t1:.*]] = bmodelica.equation_template inductions = [%{{.*}}] attributes {id = "t1"}

    // COM: x[i - 2] + x[i - 1] + x[i + 2] = 0
    %t2 = bmodelica.equation_template inductions = [%i0] attributes {id = "t2"} {
        %0 = bmodelica.variable.get @x : tensor<7x!bmodelica.real>
        %1 = bmodelica.constant 2 : index
        %2 = bmodelica.constant 1 : index
        %3 = bmodelica.sub %i0, %1 : index, index -> index
        %4 = bmodelica.sub %i0, %2 : index, index -> index
        %5 = bmodelica.add %i0, %1 : index, index -> index
        %6 = bmodelica.tensor.extract %0[%3] : tensor<7x!bmodelica.real>
        %7 = bmodelica.tensor.extract %0[%4] : tensor<7x!bmodelica.real>
        %8 = bmodelica.tensor.extract %0[%5] : tensor<7x!bmodelica.real>
        %9 = bmodelica.add %6, %7 : !bmodelica.real, !bmodelica.real -> !bmodelica.real
        %10 = bmodelica.add %9, %8 : !bmodelica.real, !bmodelica.real -> !bmodelica.real
        %11 = bmodelica.constant #bmodelica<real 0.0>
        %12 = bmodelica.equation_side %10 : tuple<!bmodelica.real>
        %13 = bmodelica.equation_side %11 : tuple<!bmodelica.real>
        bmodelica.equation_sides %12, %13 : tuple<!bmodelica.real>, tuple<!bmodelica.real>
    }

    // CHECK-DAG: %[[t2:.*]] = bmodelica.equation_template inductions = [%{{.*}}] attributes {id = "t2"}

    // CHECK:       bmodelica.dynamic {
    // CHECK-NEXT:      bmodelica.equation_instance %[[t0]], match = <@x, {[0,0]}>
    // CHECK-NEXT:      bmodelica.equation_instance %[[t1]], indices = {[2,4]}, match = <@x, {[1,3]}>
    // CHECK-NEXT:      bmodelica.equation_instance %[[t2]], indices = {[2,4]}, match = <@x, {[4,6]}>
    // CHECK-NEXT:  }

    bmodelica.dynamic {
        bmodelica.equation_instance %t0
        bmodelica.equation_instance %t1, indices = {[2,4]}
        bmodelica.equation_instance %t2, indices = {[2,4]}
    }
}
