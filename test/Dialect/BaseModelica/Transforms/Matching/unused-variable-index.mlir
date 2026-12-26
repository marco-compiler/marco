// RUN: marco-opt %s --match --verify-diagnostics

// COM: x[2] is not used by any equation. The leaf matching removes the last
// COM: edge of x, which has an unmatched index, and the matching fails.

// COM: x[0] = 0
// COM: x[i - 1] = 0 for i in [1,2]

// expected-error @+2 {{Matching algorithm could not solve the matching problem}}
// expected-error @+1 {{Matching failed for the 'main' model}}
bmodelica.model @Test {
    bmodelica.variable @x : !bmodelica.variable<3x!bmodelica.real>

    %t0 = bmodelica.equation_template inductions = [] {
        %0 = bmodelica.variable.get @x : tensor<3x!bmodelica.real>
        %1 = bmodelica.constant 0 : index
        %2 = bmodelica.tensor.extract %0[%1] : tensor<3x!bmodelica.real>
        %3 = bmodelica.constant #bmodelica<real 0.0>
        %4 = bmodelica.equation_side %2 : tuple<!bmodelica.real>
        %5 = bmodelica.equation_side %3 : tuple<!bmodelica.real>
        bmodelica.equation_sides %4, %5 : tuple<!bmodelica.real>, tuple<!bmodelica.real>
    }

    %t1 = bmodelica.equation_template inductions = [%i] {
        %0 = bmodelica.variable.get @x : tensor<3x!bmodelica.real>
        %1 = bmodelica.constant -1 : index
        %2 = bmodelica.add %i, %1 : index, index -> index
        %3 = bmodelica.tensor.extract %0[%2] : tensor<3x!bmodelica.real>
        %4 = bmodelica.constant #bmodelica<real 0.0>
        %5 = bmodelica.equation_side %3 : tuple<!bmodelica.real>
        %6 = bmodelica.equation_side %4 : tuple<!bmodelica.real>
        bmodelica.equation_sides %5, %6 : tuple<!bmodelica.real>, tuple<!bmodelica.real>
    }

    bmodelica.dynamic {
        bmodelica.equation_instance %t0
        bmodelica.equation_instance %t1, indices = {[1,2]}
    }
}
