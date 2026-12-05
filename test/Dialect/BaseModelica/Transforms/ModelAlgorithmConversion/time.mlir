// RUN: marco-opt %s --split-input-file --convert-model-algorithms | FileCheck %s

// COM: The equations must depend on the time used by the algorithm. The name of
// COM: the argument is changed if a variable of the function has the same one.

// CHECK-LABEL: @Test
// CHECK:       bmodelica.equation_template
// CHECK:           %[[time:.*]] = bmodelica.time
// CHECK:           bmodelica.call @[[function:.*]](%[[time]])
// CHECK:       bmodelica.function @[[function]]
// CHECK:       bmodelica.variable @[[arg:time_[0-9]+]] : !bmodelica.variable<!bmodelica.real, input>
// CHECK:       bmodelica.algorithm
// CHECK-NOT:   bmodelica.time :
// CHECK:       bmodelica.variable.get @[[arg]]

bmodelica.model @Test {
    bmodelica.variable @time : !bmodelica.variable<!bmodelica.real>

    bmodelica.start @time {
        %0 = bmodelica.constant #bmodelica<real 0.0>
        bmodelica.yield %0 : !bmodelica.real
    } {each = false, fixed = false}

    bmodelica.dynamic {
        bmodelica.algorithm {
            %0 = bmodelica.time : !bmodelica.real
            bmodelica.variable.set @time, %0 : !bmodelica.real
        }
    }
}

// -----

// CHECK-LABEL: @NoConflict
// CHECK:       bmodelica.function
// CHECK:       bmodelica.variable @time : !bmodelica.variable<!bmodelica.real, input>
// CHECK:       bmodelica.variable.get @time

bmodelica.model @NoConflict {
    bmodelica.variable @x : !bmodelica.variable<!bmodelica.real>

    bmodelica.start @x {
        %0 = bmodelica.constant #bmodelica<real 0.0>
        bmodelica.yield %0 : !bmodelica.real
    } {each = false, fixed = false}

    bmodelica.dynamic {
        bmodelica.algorithm {
            %0 = bmodelica.time : !bmodelica.real
            bmodelica.variable.set @x, %0 : !bmodelica.real
        }
    }
}
