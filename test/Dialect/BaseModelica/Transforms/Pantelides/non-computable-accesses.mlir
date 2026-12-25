// RUN: marco-opt %s --pantelides --verify-diagnostics

// COM: The index of the access to x depends on the value of the parameter n,
// COM: and thus the accesses of the equation can't be computed.

bmodelica.model @NonComputableAccessesPantelides {
    bmodelica.variable @n : !bmodelica.variable<!bmodelica.int, parameter>
    bmodelica.variable @x : !bmodelica.variable<3x!bmodelica.real>
    bmodelica.variable @y : !bmodelica.variable<!bmodelica.real>

    // expected-error @+1 {{the variable accesses of the equation can't be computed}}
    %t0 = bmodelica.equation_template inductions = [] {
        %0 = bmodelica.variable.get @y : !bmodelica.real
        %1 = bmodelica.variable.get @x : tensor<3x!bmodelica.real>
        %2 = bmodelica.variable.get @n : !bmodelica.int
        %3 = bmodelica.cast %2 : !bmodelica.int -> index
        %4 = bmodelica.tensor.extract %1[%3] : tensor<3x!bmodelica.real>
        %5 = bmodelica.equation_side %0 : tuple<!bmodelica.real>
        %6 = bmodelica.equation_side %4 : tuple<!bmodelica.real>
        bmodelica.equation_sides %5, %6 : tuple<!bmodelica.real>, tuple<!bmodelica.real>
    }

    bmodelica.dynamic {
        bmodelica.equation_instance %t0
    }
}
