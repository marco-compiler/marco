// RUN: marco-opt %s --split-input-file --promote-variables-to-parameters | FileCheck %s

// COM: Parameters can't be written, also if the initial equations already
// COM: handle all of their indices.

// CHECK-LABEL: @InitializedArray
// CHECK:       bmodelica.variable @x : !bmodelica.variable<2x!bmodelica.real, parameter>
// CHECK:       bmodelica.initial
// CHECK:           bmodelica.equation_instance
// CHECK-NOT:   bmodelica.equation_instance

bmodelica.model @InitializedArray {
    bmodelica.variable @x : !bmodelica.variable<2x!bmodelica.real>

    %t0 = bmodelica.equation_template inductions = [%i0] {
        %0 = bmodelica.variable.get @x : tensor<2x!bmodelica.real>
        %1 = bmodelica.tensor.extract %0[%i0] : tensor<2x!bmodelica.real>
        %2 = bmodelica.constant #bmodelica<real 3.0>
        %3 = bmodelica.equation_side %1 : tuple<!bmodelica.real>
        %4 = bmodelica.equation_side %2 : tuple<!bmodelica.real>
        bmodelica.equation_sides %3, %4 : tuple<!bmodelica.real>, tuple<!bmodelica.real>
    }

    bmodelica.initial {
        bmodelica.scc {
            bmodelica.equation_instance %t0, indices = {[0,1]}, match = <@x, {[0,1]}>
        }
    }

    bmodelica.dynamic {
        bmodelica.scc {
            bmodelica.equation_instance %t0, indices = {[0,1]}, match = <@x, {[0,1]}>
        }
    }
}

// -----

// COM: The new initial equations are in SCCs, or they would not be solved.

// CHECK-LABEL: @UninitializedArray
// CHECK:       bmodelica.initial
// CHECK-NEXT:      bmodelica.scc
// CHECK-NEXT:          bmodelica.equation_instance

bmodelica.model @UninitializedArray {
    bmodelica.variable @x : !bmodelica.variable<2x!bmodelica.real>

    %t0 = bmodelica.equation_template inductions = [%i0] {
        %0 = bmodelica.variable.get @x : tensor<2x!bmodelica.real>
        %1 = bmodelica.tensor.extract %0[%i0] : tensor<2x!bmodelica.real>
        %2 = bmodelica.constant #bmodelica<real 3.0>
        %3 = bmodelica.equation_side %1 : tuple<!bmodelica.real>
        %4 = bmodelica.equation_side %2 : tuple<!bmodelica.real>
        bmodelica.equation_sides %3, %4 : tuple<!bmodelica.real>, tuple<!bmodelica.real>
    }

    bmodelica.dynamic {
        bmodelica.scc {
            bmodelica.equation_instance %t0, indices = {[0,1]}, match = <@x, {[0,1]}>
        }
    }
}
