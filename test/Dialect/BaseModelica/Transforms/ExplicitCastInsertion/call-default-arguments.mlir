// RUN: marco-opt %s --function-default-values-conversion --explicit-cast-insertion | FileCheck %s

// COM: The casts are inserted once the calls have all their arguments, so that
// COM: both the given arguments and the default values get the types of the
// COM: inputs.

bmodelica.function @foo {
    bmodelica.variable @x : !bmodelica.variable<!bmodelica.real, input>
    bmodelica.variable @y : !bmodelica.variable<!bmodelica.real, input>

    bmodelica.default @y {
        %0 = bmodelica.constant #bmodelica<int 1>
        bmodelica.yield %0 : !bmodelica.int
    }

    bmodelica.algorithm {
        %0 = bmodelica.variable.get @x : !bmodelica.real
        bmodelica.print %0 : !bmodelica.real
    }
}

// CHECK-LABEL: @missingArgument

func.func @missingArgument() {
    %0 = bmodelica.constant #bmodelica<int 2>
    bmodelica.call @foo(%0) : (!bmodelica.int) -> ()

    // CHECK-DAG: %[[x:.*]] = bmodelica.constant #bmodelica<int 2>
    // CHECK-DAG: %[[y:.*]] = bmodelica.constant #bmodelica<int 1>
    // CHECK-DAG: %[[xCast:.*]] = bmodelica.cast %[[x]] : !bmodelica.int -> !bmodelica.real
    // CHECK-DAG: %[[yCast:.*]] = bmodelica.cast %[[y]] : !bmodelica.int -> !bmodelica.real
    // CHECK:     bmodelica.call @foo(%[[xCast]], %[[yCast]]) : (!bmodelica.real, !bmodelica.real) -> ()

    func.return
}
