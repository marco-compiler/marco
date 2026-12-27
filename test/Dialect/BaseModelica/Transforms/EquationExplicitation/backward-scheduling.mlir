// RUN: marco-opt %s --split-input-file --equation-explicitation | FileCheck %s

// CHECK:       bmodelica.equation_function @{{[a-z_0-9]+}}
// CHECK-SAME:  (%[[lb:.*]]: index, %[[ub:.*]]: index)
// CHECK:       %[[step:.*]] = arith.constant 1 : index
// CHECK:       scf.for %[[i0:.*]] = %[[lb]] to %[[ub]] step %[[step]] {
// CHECK:           %[[offset:.*]] = arith.subi %[[i0]], %[[lb]]
// CHECK:           %[[last:.*]] = arith.subi %[[ub]], %[[step]]
// CHECK:           %[[index:.*]] = arith.subi %[[last]], %[[offset]]
// CHECK:           bmodelica.constant 1 : index
// CHECK:           %[[var:.*]] = bmodelica.qualified_variable_get @Test::@x
// CHECK:           %[[subscription:.*]] = bmodelica.array.subscription %[[var]][%[[index]]]
// CHECK:           bmodelica.array.store %[[subscription]][], %{{.*}}
// CHECK:       }
// CHECK-NEXT:  bmodelica.yield

bmodelica.model @Test {
    bmodelica.variable @x : !bmodelica.variable<10x!bmodelica.int>

    // COM: x[i] = x[i + 1]
    %t0 = bmodelica.equation_template inductions = [%i0] attributes {id = "t0"} {
        %0 = bmodelica.variable.get @x : tensor<10x!bmodelica.int>
        %1 = bmodelica.tensor.extract %0[%i0] : tensor<10x!bmodelica.int>
        %2 = bmodelica.variable.get @x : tensor<10x!bmodelica.int>
        %3 = bmodelica.constant 1 : index
        %4 = bmodelica.add %i0, %3 : index, index -> index
        %5 = bmodelica.tensor.extract %2[%4] : tensor<10x!bmodelica.int>
        %6 = bmodelica.equation_side %1 : tuple<!bmodelica.int>
        %7 = bmodelica.equation_side %5 : tuple<!bmodelica.int>
        bmodelica.equation_sides %6, %7 : tuple<!bmodelica.int>, tuple<!bmodelica.int>
    }

    bmodelica.schedule @schedule {
        bmodelica.dynamic {
            bmodelica.scc {
                bmodelica.equation_instance %t0, indices = {[0,8]}, match = <@x, {[0,8]}>, schedule = [backward]
            }
        }
    }
}
