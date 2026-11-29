// RUN: marco-opt %s --split-input-file --pure-function-inlining | FileCheck %s

// COM: The default values of the non-input variables are computed in the
// COM: order of their dependencies, which can differ from the declaration
// COM: order.

bmodelica.function @Foo attributes {inline = true} {
    bmodelica.variable @x : !bmodelica.variable<!bmodelica.real, input>
    bmodelica.variable @z : !bmodelica.variable<!bmodelica.real, output>
    bmodelica.variable @a : !bmodelica.variable<!bmodelica.real>
    bmodelica.variable @b : !bmodelica.variable<!bmodelica.real>

    bmodelica.default @a {
        %0 = bmodelica.variable.get @b : !bmodelica.real
        %1 = bmodelica.constant #bmodelica<real 1.0>
        %2 = bmodelica.add %0, %1 : !bmodelica.real, !bmodelica.real -> !bmodelica.real
        bmodelica.yield %2 : !bmodelica.real
    }

    bmodelica.default @b {
        %0 = bmodelica.variable.get @x : !bmodelica.real
        %1 = bmodelica.constant #bmodelica<real 2.0>
        %2 = bmodelica.mul %0, %1 : !bmodelica.real, !bmodelica.real -> !bmodelica.real
        bmodelica.yield %2 : !bmodelica.real
    }

    bmodelica.algorithm {
        %0 = bmodelica.variable.get @a : !bmodelica.real
        bmodelica.variable.set @z, %0 : !bmodelica.real
    }
}

// CHECK-LABEL: @nonInputDependencies

bmodelica.model @nonInputDependencies {
    bmodelica.variable @p : !bmodelica.variable<!bmodelica.real>
    bmodelica.variable @q : !bmodelica.variable<!bmodelica.real>

    bmodelica.dynamic {
        bmodelica.equation {
            %0 = bmodelica.variable.get @p : !bmodelica.real
            %1 = bmodelica.call @Foo(%0) : (!bmodelica.real) -> !bmodelica.real
            %2 = bmodelica.variable.get @q : !bmodelica.real
            %3 = bmodelica.equation_side %1 : tuple<!bmodelica.real>
            %4 = bmodelica.equation_side %2 : tuple<!bmodelica.real>
            bmodelica.equation_sides %3, %4 : tuple<!bmodelica.real>, tuple<!bmodelica.real>

            // CHECK-DAG:   %[[p:.*]] = bmodelica.variable.get @p
            // CHECK-DAG:   %[[two:.*]] = bmodelica.constant #bmodelica<real 2.000000e+00>
            // CHECK-DAG:   %[[b:.*]] = bmodelica.mul %[[p]], %[[two]]
            // CHECK-DAG:   %[[one:.*]] = bmodelica.constant #bmodelica<real 1.000000e+00>
            // CHECK-DAG:   %[[a:.*]] = bmodelica.add %[[b]], %[[one]]
            // CHECK-DAG:   %[[lhs:.*]] = bmodelica.equation_side %[[a]]
            // CHECK:       bmodelica.equation_sides %[[lhs]]
        }
    }
}

