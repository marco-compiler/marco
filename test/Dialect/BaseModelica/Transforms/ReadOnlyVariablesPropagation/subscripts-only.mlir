// RUN: marco-opt %s --split-input-file --pass-pipeline="builtin.module(propagate-read-only-variables{subscripts-only=true})" | FileCheck %s

// COM: Only the reads whose values are used, also through other operations,
// COM: as subscripts are propagated.

// CHECK-LABEL: @subscriptsOnly

bmodelica.model @subscriptsOnly {
    bmodelica.variable @n : !bmodelica.variable<!bmodelica.int, parameter>
    bmodelica.variable @x : !bmodelica.variable<3x!bmodelica.real>
    bmodelica.variable @y : !bmodelica.variable<!bmodelica.real>

    bmodelica.binding_equation @n {
        %0 = bmodelica.constant #bmodelica<int 3>
        bmodelica.yield %0 : !bmodelica.int
    }

    bmodelica.dynamic {
        bmodelica.equation {
            %0 = bmodelica.variable.get @y : !bmodelica.real
            %1 = bmodelica.variable.get @x : tensor<3x!bmodelica.real>
            %2 = bmodelica.variable.get @n : !bmodelica.int
            %3 = bmodelica.constant 1 : index
            %4 = bmodelica.cast %2 : !bmodelica.int -> index
            %5 = bmodelica.sub %4, %3 : index, index -> index
            %6 = bmodelica.tensor.extract %1[%5] : tensor<3x!bmodelica.real>
            %7 = bmodelica.variable.get @n : !bmodelica.int
            %8 = bmodelica.mul %6, %7 : !bmodelica.real, !bmodelica.int -> !bmodelica.real
            %9 = bmodelica.equation_side %0 : tuple<!bmodelica.real>
            %10 = bmodelica.equation_side %8 : tuple<!bmodelica.real>
            bmodelica.equation_sides %9, %10 : tuple<!bmodelica.real>, tuple<!bmodelica.real>
        }
    }

    // CHECK:       bmodelica.equation
    // CHECK:           %[[n:.*]] = bmodelica.constant #bmodelica<int 3>
    // CHECK:           %[[cast:.*]] = bmodelica.cast %[[n]]
    // CHECK:           %[[index:.*]] = bmodelica.sub %[[cast]]
    // CHECK:           %[[extract:.*]] = bmodelica.tensor.extract %{{.*}}[%[[index]]]
    // CHECK:           %[[nRead:.*]] = bmodelica.variable.get @n
    // CHECK:           bmodelica.mul %[[extract]], %[[nRead]]
}

// -----

// COM: The bindings of the propagated variables are propagated too.

// CHECK-LABEL: @chainedBindings

bmodelica.model @chainedBindings {
    bmodelica.variable @n : !bmodelica.variable<!bmodelica.int, parameter>
    bmodelica.variable @m : !bmodelica.variable<!bmodelica.int, parameter>
    bmodelica.variable @x : !bmodelica.variable<3x!bmodelica.real>
    bmodelica.variable @y : !bmodelica.variable<!bmodelica.real>

    bmodelica.binding_equation @n {
        %0 = bmodelica.constant #bmodelica<int 3>
        bmodelica.yield %0 : !bmodelica.int
    }

    bmodelica.binding_equation @m {
        %0 = bmodelica.variable.get @n : !bmodelica.int
        %1 = bmodelica.constant #bmodelica<int 1>
        %2 = bmodelica.sub %0, %1 : !bmodelica.int, !bmodelica.int -> !bmodelica.int
        bmodelica.yield %2 : !bmodelica.int
    }

    bmodelica.dynamic {
        bmodelica.equation {
            %0 = bmodelica.variable.get @y : !bmodelica.real
            %1 = bmodelica.variable.get @x : tensor<3x!bmodelica.real>
            %2 = bmodelica.variable.get @m : !bmodelica.int
            %3 = bmodelica.cast %2 : !bmodelica.int -> index
            %4 = bmodelica.tensor.extract %1[%3] : tensor<3x!bmodelica.real>
            %5 = bmodelica.equation_side %0 : tuple<!bmodelica.real>
            %6 = bmodelica.equation_side %4 : tuple<!bmodelica.real>
            bmodelica.equation_sides %5, %6 : tuple<!bmodelica.real>, tuple<!bmodelica.real>
        }
    }

    // CHECK:       bmodelica.equation
    // CHECK-NOT:       bmodelica.variable.get @m
    // CHECK-NOT:       bmodelica.variable.get @n
    // CHECK:           bmodelica.tensor.extract
}

// -----

// COM: The iterables of the reductions are considered as subscripts.

// CHECK-LABEL: @reductionIterable

bmodelica.model @reductionIterable {
    bmodelica.variable @n : !bmodelica.variable<!bmodelica.int, parameter>
    bmodelica.variable @x : !bmodelica.variable<3x!bmodelica.real>
    bmodelica.variable @y : !bmodelica.variable<!bmodelica.real>

    bmodelica.binding_equation @n {
        %0 = bmodelica.constant #bmodelica<int 3>
        bmodelica.yield %0 : !bmodelica.int
    }

    bmodelica.dynamic {
        bmodelica.equation {
            %0 = bmodelica.variable.get @y : !bmodelica.real
            %1 = bmodelica.constant #bmodelica<int 1> : !bmodelica.int
            %2 = bmodelica.variable.get @n : !bmodelica.int
            %3 = bmodelica.range.bounded %1, %2, %1 : !bmodelica.int, !bmodelica.int, !bmodelica.int -> !bmodelica<range !bmodelica.int>
            %4 = bmodelica.reduction "add", iterables = [%3], inductions = [%i: !bmodelica.int] {
                %5 = bmodelica.variable.get @x : tensor<3x!bmodelica.real>
                %6 = bmodelica.cast %i : !bmodelica.int -> index
                %7 = bmodelica.constant 1 : index
                %8 = bmodelica.sub %6, %7 : index, index -> index
                %9 = bmodelica.tensor.extract %5[%8] : tensor<3x!bmodelica.real>
                bmodelica.yield %9 : !bmodelica.real
            } : (!bmodelica<range !bmodelica.int>) -> !bmodelica.real
            %10 = bmodelica.equation_side %0 : tuple<!bmodelica.real>
            %11 = bmodelica.equation_side %4 : tuple<!bmodelica.real>
            bmodelica.equation_sides %10, %11 : tuple<!bmodelica.real>, tuple<!bmodelica.real>
        }
    }

    // CHECK:       bmodelica.equation
    // CHECK-NOT:       bmodelica.variable.get @n
    // CHECK:           %[[n:.*]] = bmodelica.constant #bmodelica<int 3>
    // CHECK-NOT:       bmodelica.variable.get @n
    // CHECK:           bmodelica.range.bounded %{{.*}}, %[[n]], %{{.*}}
}
