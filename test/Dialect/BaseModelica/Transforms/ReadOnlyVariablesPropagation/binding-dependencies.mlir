// RUN: marco-opt %s --propagate-read-only-variables | FileCheck %s

// COM: The bindings read by other bindings are propagated first, whatever the
// COM: order of their declarations.

// CHECK-LABEL: @Test
// CHECK:       bmodelica.binding_equation @r
// CHECK-NOT:       bmodelica.variable.get
// CHECK:       bmodelica.binding_equation @q
// CHECK-NOT:       bmodelica.variable.get
// CHECK:       bmodelica.dynamic
// CHECK-NEXT:      bmodelica.equation
// CHECK-NEXT:          bmodelica.variable.get @x
// CHECK-NOT:           bmodelica.variable.get
// CHECK:               bmodelica.equation_sides

bmodelica.model @Test {
    bmodelica.variable @r : !bmodelica.variable<!bmodelica.int, parameter>
    bmodelica.variable @q : !bmodelica.variable<!bmodelica.int, parameter>
    bmodelica.variable @p : !bmodelica.variable<!bmodelica.int, parameter>
    bmodelica.variable @x : !bmodelica.variable<!bmodelica.int>

    bmodelica.binding_equation @r {
        %0 = bmodelica.variable.get @q : !bmodelica.int
        %1 = bmodelica.constant #bmodelica<int 1>
        %2 = bmodelica.add %0, %1 : !bmodelica.int, !bmodelica.int -> !bmodelica.int
        bmodelica.yield %2 : !bmodelica.int
    }

    bmodelica.binding_equation @q {
        %0 = bmodelica.variable.get @p : !bmodelica.int
        %1 = bmodelica.constant #bmodelica<int 1>
        %2 = bmodelica.add %0, %1 : !bmodelica.int, !bmodelica.int -> !bmodelica.int
        bmodelica.yield %2 : !bmodelica.int
    }

    bmodelica.binding_equation @p {
        %0 = bmodelica.constant #bmodelica<int 2>
        bmodelica.yield %0 : !bmodelica.int
    }

    bmodelica.dynamic {
        bmodelica.equation {
            %0 = bmodelica.variable.get @x : !bmodelica.int
            %1 = bmodelica.variable.get @r : !bmodelica.int
            %2 = bmodelica.equation_side %0 : tuple<!bmodelica.int>
            %3 = bmodelica.equation_side %1 : tuple<!bmodelica.int>
            bmodelica.equation_sides %2, %3 : tuple<!bmodelica.int>, tuple<!bmodelica.int>
        }
    }
}
