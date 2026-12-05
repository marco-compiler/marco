// RUN: marco-opt %s --split-input-file --verify-diagnostics

// COM: The default values can't depend on each other.

bmodelica.function @inputs {
    bmodelica.variable @x : !bmodelica.variable<!bmodelica.real, input>
    bmodelica.variable @y : !bmodelica.variable<!bmodelica.real, input>

    // expected-error @+1 {{the default values of 'x' and 'y' depend on each other}}
    bmodelica.default @x {
        %0 = bmodelica.variable.get @y : !bmodelica.real
        bmodelica.yield %0 : !bmodelica.real
    }

    bmodelica.default @y {
        %0 = bmodelica.variable.get @x : !bmodelica.real
        bmodelica.yield %0 : !bmodelica.real
    }
}

// -----

bmodelica.function @protected {
    bmodelica.variable @x : !bmodelica.variable<!bmodelica.real, input>
    bmodelica.variable @a : !bmodelica.variable<!bmodelica.real>
    bmodelica.variable @b : !bmodelica.variable<!bmodelica.real>
    bmodelica.variable @c : !bmodelica.variable<!bmodelica.real>

    // expected-error @+1 {{the default values of 'a', 'b' and 'c' depend on each other}}
    bmodelica.default @a {
        %0 = bmodelica.variable.get @c : !bmodelica.real
        bmodelica.yield %0 : !bmodelica.real
    }

    bmodelica.default @b {
        %0 = bmodelica.variable.get @a : !bmodelica.real
        %1 = bmodelica.variable.get @x : !bmodelica.real
        %2 = bmodelica.add %0, %1 : !bmodelica.real, !bmodelica.real -> !bmodelica.real
        bmodelica.yield %2 : !bmodelica.real
    }

    bmodelica.default @c {
        %0 = bmodelica.variable.get @b : !bmodelica.real
        bmodelica.yield %0 : !bmodelica.real
    }
}

// -----

bmodelica.function @itself {
    bmodelica.variable @a : !bmodelica.variable<!bmodelica.real>

    // expected-error @+1 {{the default value of 'a' depends on itself}}
    bmodelica.default @a {
        %0 = bmodelica.variable.get @a : !bmodelica.real
        bmodelica.yield %0 : !bmodelica.real
    }
}
