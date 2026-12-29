// RUN: marco-opt %s --split-input-file --ida | FileCheck %s

// COM: The states do not depend on the cycle, which is left out of IDA.

// CHECK-LABEL: bmodelica.model @independentCycle
// CHECK:       bmodelica.schedule @dynamic {
// CHECK-NEXT:      bmodelica.dynamic {
// CHECK-NEXT:          bmodelica.scc {
// CHECK-NEXT:              bmodelica.equation_instance %{{.*}}, match = @y
// CHECK-NEXT:              bmodelica.equation_instance %{{.*}}, match = @z
// CHECK-NEXT:          }
// CHECK-NOT:   ida.add_algebraic_variable
// CHECK:       ida.add_state_variable
// CHECK-NOT:   ida.add_algebraic_variable

bmodelica.model @independentCycle der = [<@x, @der_x>] {
    bmodelica.variable @x : !bmodelica.variable<!bmodelica.real>
    bmodelica.variable @der_x : !bmodelica.variable<!bmodelica.real>
    bmodelica.variable @y : !bmodelica.variable<!bmodelica.real>
    bmodelica.variable @z : !bmodelica.variable<!bmodelica.real>

    // COM: der(x) = x
    %t0 = bmodelica.equation_template inductions = [] {
        %0 = bmodelica.variable.get @der_x : !bmodelica.real
        %1 = bmodelica.variable.get @x : !bmodelica.real
        %2 = bmodelica.equation_side %0 : tuple<!bmodelica.real>
        %3 = bmodelica.equation_side %1 : tuple<!bmodelica.real>
        bmodelica.equation_sides %2, %3 : tuple<!bmodelica.real>, tuple<!bmodelica.real>
    }

    // COM: y = x - z
    %t1 = bmodelica.equation_template inductions = [] {
        %0 = bmodelica.variable.get @y : !bmodelica.real
        %1 = bmodelica.variable.get @x : !bmodelica.real
        %2 = bmodelica.variable.get @z : !bmodelica.real
        %3 = bmodelica.sub %1, %2 : !bmodelica.real, !bmodelica.real -> !bmodelica.real
        %4 = bmodelica.equation_side %0 : tuple<!bmodelica.real>
        %5 = bmodelica.equation_side %3 : tuple<!bmodelica.real>
        bmodelica.equation_sides %4, %5 : tuple<!bmodelica.real>, tuple<!bmodelica.real>
    }

    // COM: z = y
    %t2 = bmodelica.equation_template inductions = [] {
        %0 = bmodelica.variable.get @z : !bmodelica.real
        %1 = bmodelica.variable.get @y : !bmodelica.real
        %2 = bmodelica.equation_side %0 : tuple<!bmodelica.real>
        %3 = bmodelica.equation_side %1 : tuple<!bmodelica.real>
        bmodelica.equation_sides %2, %3 : tuple<!bmodelica.real>, tuple<!bmodelica.real>
    }

    bmodelica.dynamic {
        bmodelica.scc {
            bmodelica.equation_instance %t0, match = @der_x
        }
        bmodelica.scc {
            bmodelica.equation_instance %t1, match = @y
            bmodelica.equation_instance %t2, match = @z
        }
    }
}

// -----

// COM: The derivative depends on the cycle through an explicit equation.

// CHECK-LABEL: bmodelica.model @neededCycle
// CHECK:       bmodelica.schedule @dynamic {
// CHECK-NEXT:      bmodelica.dynamic {
// CHECK-NEXT:          bmodelica.scc {
// CHECK-NEXT:              bmodelica.equation_instance %{{.*}}, match = @w
// CHECK-NEXT:          }
// CHECK-NEXT:      }
// CHECK-COUNT-2: ida.add_algebraic_variable
// CHECK-NOT:   ida.add_algebraic_variable
// CHECK:       ida.add_state_variable

bmodelica.model @neededCycle der = [<@x, @der_x>] {
    bmodelica.variable @x : !bmodelica.variable<!bmodelica.real>
    bmodelica.variable @der_x : !bmodelica.variable<!bmodelica.real>
    bmodelica.variable @w : !bmodelica.variable<!bmodelica.real>
    bmodelica.variable @y : !bmodelica.variable<!bmodelica.real>
    bmodelica.variable @z : !bmodelica.variable<!bmodelica.real>

    // COM: der(x) = w
    %t0 = bmodelica.equation_template inductions = [] {
        %0 = bmodelica.variable.get @der_x : !bmodelica.real
        %1 = bmodelica.variable.get @w : !bmodelica.real
        %2 = bmodelica.equation_side %0 : tuple<!bmodelica.real>
        %3 = bmodelica.equation_side %1 : tuple<!bmodelica.real>
        bmodelica.equation_sides %2, %3 : tuple<!bmodelica.real>, tuple<!bmodelica.real>
    }

    // COM: w = y
    %t1 = bmodelica.equation_template inductions = [] {
        %0 = bmodelica.variable.get @w : !bmodelica.real
        %1 = bmodelica.variable.get @y : !bmodelica.real
        %2 = bmodelica.equation_side %0 : tuple<!bmodelica.real>
        %3 = bmodelica.equation_side %1 : tuple<!bmodelica.real>
        bmodelica.equation_sides %2, %3 : tuple<!bmodelica.real>, tuple<!bmodelica.real>
    }

    // COM: y = x - z
    %t2 = bmodelica.equation_template inductions = [] {
        %0 = bmodelica.variable.get @y : !bmodelica.real
        %1 = bmodelica.variable.get @x : !bmodelica.real
        %2 = bmodelica.variable.get @z : !bmodelica.real
        %3 = bmodelica.sub %1, %2 : !bmodelica.real, !bmodelica.real -> !bmodelica.real
        %4 = bmodelica.equation_side %0 : tuple<!bmodelica.real>
        %5 = bmodelica.equation_side %3 : tuple<!bmodelica.real>
        bmodelica.equation_sides %4, %5 : tuple<!bmodelica.real>, tuple<!bmodelica.real>
    }

    // COM: z = y
    %t3 = bmodelica.equation_template inductions = [] {
        %0 = bmodelica.variable.get @z : !bmodelica.real
        %1 = bmodelica.variable.get @y : !bmodelica.real
        %2 = bmodelica.equation_side %0 : tuple<!bmodelica.real>
        %3 = bmodelica.equation_side %1 : tuple<!bmodelica.real>
        bmodelica.equation_sides %2, %3 : tuple<!bmodelica.real>, tuple<!bmodelica.real>
    }

    bmodelica.dynamic {
        bmodelica.scc {
            bmodelica.equation_instance %t2, match = @y
            bmodelica.equation_instance %t3, match = @z
        }
        bmodelica.scc {
            bmodelica.equation_instance %t1, match = @w
        }
        bmodelica.scc {
            bmodelica.equation_instance %t0, match = @der_x
        }
    }
}
