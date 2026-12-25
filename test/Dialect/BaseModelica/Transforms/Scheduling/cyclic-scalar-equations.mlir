// RUN: marco-opt %s --split-input-file --schedule | FileCheck %s

// COM: for i in 1:3 loop
// COM:   x[i] = x[i - 1] + x[i + 1]
// COM:
// COM: The equation can't be scheduled as a range, and its scalar equations
// COM: depend cyclically on each other. They are thus kept in the same SCC.

// CHECK-LABEL: @Test

bmodelica.model @Test {
    bmodelica.variable @x : !bmodelica.variable<5x!bmodelica.real>

    %t0 = bmodelica.equation_template inductions = [%i0] attributes {id = "t0"} {
        %0 = bmodelica.variable.get @x : tensor<5x!bmodelica.real>
        %1 = bmodelica.tensor.extract %0[%i0] : tensor<5x!bmodelica.real>
        %2 = bmodelica.constant 1 : index
        %3 = bmodelica.sub %i0, %2 : index, index -> index
        %4 = bmodelica.tensor.extract %0[%3] : tensor<5x!bmodelica.real>
        %5 = bmodelica.add %i0, %2 : index, index -> index
        %6 = bmodelica.tensor.extract %0[%5] : tensor<5x!bmodelica.real>
        %7 = bmodelica.add %4, %6 : !bmodelica.real, !bmodelica.real -> !bmodelica.real
        %8 = bmodelica.equation_side %1 : tuple<!bmodelica.real>
        %9 = bmodelica.equation_side %7 : tuple<!bmodelica.real>
        bmodelica.equation_sides %8, %9 : tuple<!bmodelica.real>, tuple<!bmodelica.real>
    }

    // CHECK-DAG: %[[t0:.*]] = bmodelica.equation_template inductions = [{{.*}}] attributes {id = "t0"}

    bmodelica.schedule @schedule {
        bmodelica.dynamic {
            bmodelica.scc {
                bmodelica.equation_instance %t0, indices = {[1,3]}, match = <@x, {[1,3]}>
            }

            // CHECK:       bmodelica.scc {
            // CHECK-NEXT:      bmodelica.equation_instance %[[t0]], indices = {[3,3]}, match = <@x, {[3,3]}>, schedule = [unknown]
            // CHECK-NEXT:      bmodelica.equation_instance %[[t0]], indices = {[2,2]}, match = <@x, {[2,2]}>, schedule = [unknown]
            // CHECK-NEXT:      bmodelica.equation_instance %[[t0]], indices = {[1,1]}, match = <@x, {[1,1]}>, schedule = [unknown]
            // CHECK-NEXT:  }
            // CHECK-NOT:   bmodelica.scc
        }
    }
}
