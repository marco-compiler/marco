// RUN: marco-opt %s --scc-solving-substitution --verify-diagnostics | FileCheck %s

// COM: The function has no inverse, and thus the SCC can't be solved by
// COM: substitution. It is left unchanged, without reporting errors, as it may
// COM: still be solved in other ways.

// CHECK:       bmodelica.dynamic {
// CHECK-NEXT:      bmodelica.scc {
// CHECK-NEXT:          bmodelica.equation_instance %{{.*}}, match = @y
// CHECK-NEXT:          bmodelica.equation_instance %{{.*}}, match = @x
// CHECK-NEXT:      }
// CHECK-NEXT:  }

bmodelica.model @Test {
    bmodelica.variable @x : !bmodelica.variable<!bmodelica.real>
    bmodelica.variable @y : !bmodelica.variable<!bmodelica.real>

    // COM: x = f(y)
    %t0 = bmodelica.equation_template inductions = [] {
        %0 = bmodelica.variable.get @x : !bmodelica.real
        %1 = bmodelica.variable.get @y : !bmodelica.real
        %2 = bmodelica.call @f(%1) : (!bmodelica.real) -> !bmodelica.real
        %3 = bmodelica.equation_side %0 : tuple<!bmodelica.real>
        %4 = bmodelica.equation_side %2 : tuple<!bmodelica.real>
        bmodelica.equation_sides %3, %4 : tuple<!bmodelica.real>, tuple<!bmodelica.real>
    }

    // COM: y = x + 1
    %t1 = bmodelica.equation_template inductions = [] {
        %0 = bmodelica.variable.get @y : !bmodelica.real
        %1 = bmodelica.variable.get @x : !bmodelica.real
        %2 = bmodelica.constant #bmodelica<real 1.0> : !bmodelica.real
        %3 = bmodelica.add %1, %2 : !bmodelica.real, !bmodelica.real -> !bmodelica.real
        %4 = bmodelica.equation_side %0 : tuple<!bmodelica.real>
        %5 = bmodelica.equation_side %3 : tuple<!bmodelica.real>
        bmodelica.equation_sides %4, %5 : tuple<!bmodelica.real>, tuple<!bmodelica.real>
    }

    bmodelica.dynamic {
        bmodelica.scc {
            bmodelica.equation_instance %t0, match = @y
            bmodelica.equation_instance %t1, match = @x
        }
    }
}

bmodelica.function @f {
    bmodelica.variable @u : !bmodelica.variable<!bmodelica.real, input>
    bmodelica.variable @v : !bmodelica.variable<!bmodelica.real, output>

    bmodelica.algorithm {
        %0 = bmodelica.variable.get @u : !bmodelica.real
        %1 = bmodelica.pow %0, %0 : !bmodelica.real, !bmodelica.real -> !bmodelica.real
        bmodelica.variable.set @v, %1 : !bmodelica.real
    }
}
