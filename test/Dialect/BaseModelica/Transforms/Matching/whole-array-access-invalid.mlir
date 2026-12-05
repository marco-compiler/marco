// RUN: marco-opt %s --match --verify-diagnostics

// COM: Only the reductions implementing the tensor reduction interface are
// COM: rewritten to access the matched element on its own.

// COM: x[0] = 0
// COM: x[1] = 0
// COM: max(x) = 0

// expected-error @+1 {{Matching failed for the 'main' model}}
bmodelica.model @Test {
    bmodelica.variable @x : !bmodelica.variable<3x!bmodelica.real>

    %t0 = bmodelica.equation_template inductions = [] {
        %0 = bmodelica.constant 0 : index
        %1 = bmodelica.variable.get @x : tensor<3x!bmodelica.real>
        %2 = bmodelica.tensor.extract %1[%0] : tensor<3x!bmodelica.real>
        %3 = bmodelica.constant #bmodelica<real 0.0>
        %4 = bmodelica.equation_side %2 : tuple<!bmodelica.real>
        %5 = bmodelica.equation_side %3 : tuple<!bmodelica.real>
        bmodelica.equation_sides %4, %5 : tuple<!bmodelica.real>, tuple<!bmodelica.real>
    }

    %t1 = bmodelica.equation_template inductions = [] {
        %0 = bmodelica.constant 1 : index
        %1 = bmodelica.variable.get @x : tensor<3x!bmodelica.real>
        %2 = bmodelica.tensor.extract %1[%0] : tensor<3x!bmodelica.real>
        %3 = bmodelica.constant #bmodelica<real 0.0>
        %4 = bmodelica.equation_side %2 : tuple<!bmodelica.real>
        %5 = bmodelica.equation_side %3 : tuple<!bmodelica.real>
        bmodelica.equation_sides %4, %5 : tuple<!bmodelica.real>, tuple<!bmodelica.real>
    }

    %t2 = bmodelica.equation_template inductions = [] {
        %0 = bmodelica.variable.get @x : tensor<3x!bmodelica.real>
        %1 = bmodelica.max %0 : tensor<3x!bmodelica.real> -> !bmodelica.real
        %2 = bmodelica.constant #bmodelica<real 0.0>
        %3 = bmodelica.equation_side %1 : tuple<!bmodelica.real>
        %4 = bmodelica.equation_side %2 : tuple<!bmodelica.real>
        bmodelica.equation_sides %3, %4 : tuple<!bmodelica.real>, tuple<!bmodelica.real>
    }

    bmodelica.dynamic {
        bmodelica.equation_instance %t0
        bmodelica.equation_instance %t1

        // expected-error @+1 {{the equation is needed to compute an element of 'x', but it uses 'x' only as a whole}}
        bmodelica.equation_instance %t2
    }
}
