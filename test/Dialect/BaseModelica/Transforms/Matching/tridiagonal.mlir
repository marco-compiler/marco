// RUN: marco-opt %s --match | FileCheck %s

// COM: -2 * x[0] + x[1] = 0
// COM: for i in 1:8
// COM:   x[i - 1] - 3 * x[i] + x[i + 1] = 0
// COM: x[8] - 3 * x[9] = 0

bmodelica.model @Test {
    bmodelica.variable @x : !bmodelica.variable<10x!bmodelica.real>

    // COM: -2 * x[0] + x[1] = 0
    %t0 = bmodelica.equation_template inductions = [] attributes {id = "t0"} {
        %0 = bmodelica.variable.get @x : tensor<10x!bmodelica.real>
        %1 = bmodelica.constant 0 : index
        %2 = bmodelica.constant 1 : index
        %3 = bmodelica.tensor.extract %0[%1] : tensor<10x!bmodelica.real>
        %4 = bmodelica.tensor.extract %0[%2] : tensor<10x!bmodelica.real>
        %5 = bmodelica.constant #bmodelica<real -2.0>
        %6 = bmodelica.mul %5, %3 : !bmodelica.real, !bmodelica.real -> !bmodelica.real
        %7 = bmodelica.add %6, %4 : !bmodelica.real, !bmodelica.real -> !bmodelica.real
        %8 = bmodelica.constant #bmodelica<real 0.0>
        %9 = bmodelica.equation_side %7 : tuple<!bmodelica.real>
        %10 = bmodelica.equation_side %8 : tuple<!bmodelica.real>
        bmodelica.equation_sides %9, %10 : tuple<!bmodelica.real>, tuple<!bmodelica.real>
    }

    // CHECK-DAG: %[[t0:.*]] = bmodelica.equation_template inductions = [] attributes {id = "t0"}

    // COM: x[i - 1] - 3 * x[i] + x[i + 1] = 0
    %t1 = bmodelica.equation_template inductions = [%i0] attributes {id = "t1"} {
        %0 = bmodelica.variable.get @x : tensor<10x!bmodelica.real>
        %1 = bmodelica.constant 1 : index
        %2 = bmodelica.sub %i0, %1 : index, index -> index
        %3 = bmodelica.add %i0, %1 : index, index -> index
        %4 = bmodelica.tensor.extract %0[%2] : tensor<10x!bmodelica.real>
        %5 = bmodelica.tensor.extract %0[%i0] : tensor<10x!bmodelica.real>
        %6 = bmodelica.tensor.extract %0[%3] : tensor<10x!bmodelica.real>
        %7 = bmodelica.constant #bmodelica<real 3.0>
        %8 = bmodelica.mul %7, %5 : !bmodelica.real, !bmodelica.real -> !bmodelica.real
        %9 = bmodelica.sub %4, %8 : !bmodelica.real, !bmodelica.real -> !bmodelica.real
        %10 = bmodelica.add %9, %6 : !bmodelica.real, !bmodelica.real -> !bmodelica.real
        %11 = bmodelica.constant #bmodelica<real 0.0>
        %12 = bmodelica.equation_side %10 : tuple<!bmodelica.real>
        %13 = bmodelica.equation_side %11 : tuple<!bmodelica.real>
        bmodelica.equation_sides %12, %13 : tuple<!bmodelica.real>, tuple<!bmodelica.real>
    }

    // CHECK-DAG: %[[t1:.*]] = bmodelica.equation_template inductions = [%{{.*}}] attributes {id = "t1"}

    // COM: x[8] - 3 * x[9] = 0
    %t2 = bmodelica.equation_template inductions = [] attributes {id = "t2"} {
        %0 = bmodelica.variable.get @x : tensor<10x!bmodelica.real>
        %1 = bmodelica.constant 8 : index
        %2 = bmodelica.constant 9 : index
        %3 = bmodelica.tensor.extract %0[%1] : tensor<10x!bmodelica.real>
        %4 = bmodelica.tensor.extract %0[%2] : tensor<10x!bmodelica.real>
        %5 = bmodelica.constant #bmodelica<real 3.0>
        %6 = bmodelica.mul %5, %4 : !bmodelica.real, !bmodelica.real -> !bmodelica.real
        %7 = bmodelica.sub %3, %6 : !bmodelica.real, !bmodelica.real -> !bmodelica.real
        %8 = bmodelica.constant #bmodelica<real 0.0>
        %9 = bmodelica.equation_side %7 : tuple<!bmodelica.real>
        %10 = bmodelica.equation_side %8 : tuple<!bmodelica.real>
        bmodelica.equation_sides %9, %10 : tuple<!bmodelica.real>, tuple<!bmodelica.real>
    }

    // CHECK-DAG: %[[t2:.*]] = bmodelica.equation_template inductions = [] attributes {id = "t2"}

    // COM: The loop is split into the indices matched through 'x[i + 1]' and
    // COM: the ones matched through 'x[i - 1]'.

    // CHECK:       bmodelica.dynamic {
    // CHECK-NEXT:      bmodelica.equation_instance %[[t0]], match = <@x, {[1,1]}>
    // CHECK-NEXT:      bmodelica.equation_instance %[[t1]], indices = {[2,2],[4,4],[6,6],[8,8]}, match = <@x, {[3,3],[5,5],[7,7],[9,9]}>
    // CHECK-NEXT:      bmodelica.equation_instance %[[t1]], indices = {[1,1],[3,3],[5,5],[7,7]}, match = <@x, {[0,0],[2,2],[4,4],[6,6]}>
    // CHECK-NEXT:      bmodelica.equation_instance %[[t2]], match = <@x, {[8,8]}>
    // CHECK-NEXT:  }

    bmodelica.dynamic {
        bmodelica.equation_instance %t0
        bmodelica.equation_instance %t1, indices = {[1,8]}
        bmodelica.equation_instance %t2
    }
}
