// RUN: marco-opt %s --split-input-file --propagate-read-only-variables | FileCheck %s

// COM: The users of a scalar keep seeing the type of the variable.

// CHECK-LABEL: @Scalar
// CHECK:       bmodelica.dynamic
// CHECK:           %[[value:.*]] = bmodelica.constant #bmodelica<int 4000000000>
// CHECK:           %[[cast:.*]] = bmodelica.cast %[[value]] : !bmodelica.int -> !bmodelica.real
// CHECK:           bmodelica.mul %[[cast]], %[[cast]]

bmodelica.model @Scalar {
    bmodelica.variable @p : !bmodelica.variable<!bmodelica.real, parameter>
    bmodelica.variable @x : !bmodelica.variable<!bmodelica.real>

    bmodelica.binding_equation @p {
        %0 = bmodelica.constant #bmodelica<int 4000000000>
        bmodelica.yield %0 : !bmodelica.int
    }

    bmodelica.dynamic {
        bmodelica.equation {
            %0 = bmodelica.variable.get @x : !bmodelica.real
            %1 = bmodelica.variable.get @p : !bmodelica.real
            %2 = bmodelica.mul %1, %1 : !bmodelica.real, !bmodelica.real -> !bmodelica.real
            %3 = bmodelica.equation_side %0 : tuple<!bmodelica.real>
            %4 = bmodelica.equation_side %2 : tuple<!bmodelica.real>
            bmodelica.equation_sides %3, %4 : tuple<!bmodelica.real>, tuple<!bmodelica.real>
        }
    }
}

// -----

// COM: Arrays can't be converted, and thus are not propagated.

// CHECK-LABEL: @Array
// CHECK:       bmodelica.dynamic
// CHECK:           bmodelica.variable.get @p

bmodelica.model @Array {
    bmodelica.variable @p : !bmodelica.variable<2x!bmodelica.real, parameter>
    bmodelica.variable @x : !bmodelica.variable<!bmodelica.real>

    bmodelica.binding_equation @p {
        %0 = bmodelica.constant #bmodelica<int 7>
        %1 = bmodelica.tensor.broadcast %0 : !bmodelica.int -> tensor<2x!bmodelica.int>
        bmodelica.yield %1 : tensor<2x!bmodelica.int>
    }

    bmodelica.dynamic {
        bmodelica.equation {
            %0 = bmodelica.variable.get @x : !bmodelica.real
            %1 = bmodelica.variable.get @p : tensor<2x!bmodelica.real>
            %2 = bmodelica.constant 0 : index
            %3 = bmodelica.tensor.extract %1[%2] : tensor<2x!bmodelica.real>
            %4 = bmodelica.equation_side %0 : tuple<!bmodelica.real>
            %5 = bmodelica.equation_side %3 : tuple<!bmodelica.real>
            bmodelica.equation_sides %4, %5 : tuple<!bmodelica.real>, tuple<!bmodelica.real>
        }
    }
}
