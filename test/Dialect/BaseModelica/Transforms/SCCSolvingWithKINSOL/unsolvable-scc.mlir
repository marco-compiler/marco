// RUN: marco-opt %s --scc-solving-kinsol --verify-diagnostics | FileCheck %s

// COM: The Jacobian of the SCC can't be computed, as the external function has
// COM: no derivative. The SCC is left unchanged.

// CHECK:       bmodelica.schedule @schedule {
// CHECK-NEXT:      bmodelica.dynamic {
// CHECK-NEXT:          bmodelica.scc {
// CHECK-NEXT:              bmodelica.equation_instance %{{.*}}, match = @x
// CHECK-NEXT:              bmodelica.equation_instance %{{.*}}, match = @y
// CHECK-NEXT:          }
// CHECK-NEXT:      }
// CHECK-NEXT:  }

// CHECK-NOT:   kinsol.instance

bmodelica.model @Test {
    bmodelica.variable @x : !bmodelica.variable<!bmodelica.real>
    bmodelica.variable @y : !bmodelica.variable<!bmodelica.real>

    // COM: x = f(y)
    %t0 = bmodelica.equation_template inductions = [] {
        %0 = bmodelica.variable.get @x : !bmodelica.real
        %1 = bmodelica.variable.get @y : !bmodelica.real
        // expected-error @+1 {{Can't create callee derivative}}
        %2 = bmodelica.call @f(%1) : (!bmodelica.real) -> !bmodelica.real
        %3 = bmodelica.equation_side %0 : tuple<!bmodelica.real>
        %4 = bmodelica.equation_side %2 : tuple<!bmodelica.real>
        bmodelica.equation_sides %3, %4 : tuple<!bmodelica.real>, tuple<!bmodelica.real>
    }

    // COM: y = sin(x)
    %t1 = bmodelica.equation_template inductions = [] {
        %0 = bmodelica.variable.get @y : !bmodelica.real
        %1 = bmodelica.variable.get @x : !bmodelica.real
        %2 = bmodelica.sin %1 : !bmodelica.real -> !bmodelica.real
        %3 = bmodelica.equation_side %0 : tuple<!bmodelica.real>
        %4 = bmodelica.equation_side %2 : tuple<!bmodelica.real>
        bmodelica.equation_sides %3, %4 : tuple<!bmodelica.real>, tuple<!bmodelica.real>
    }

    bmodelica.schedule @schedule {
        bmodelica.dynamic {
            bmodelica.scc {
                bmodelica.equation_instance %t0, match = @x
                bmodelica.equation_instance %t1, match = @y
            }
        }
    }
}

bmodelica.function @f {
    bmodelica.variable @u : !bmodelica.variable<!bmodelica.real, input>
    bmodelica.variable @v : !bmodelica.variable<!bmodelica.real, output>

    bmodelica.algorithm {
        %0 = bmodelica.variable.get @u : !bmodelica.real
        // expected-error @+1 {{Can't get derivative}}
        %1 = bmodelica.external_call @f(%0) : (!bmodelica.real) -> !bmodelica.real
        bmodelica.variable.set @v, %1 : !bmodelica.real
    }
}
