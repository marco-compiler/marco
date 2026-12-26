// RUN: not marco -mc1 -emit-llvm --model=NonDifferentiable -o /dev/null %s 2>&1 | FileCheck %s --implicit-check-not="see current operation"

// COM: The operations are not printed within the diagnostics of the Modelica
// COM: inputs, as they refer to an IR the user has not written.

// CHECK: error: {{.*}}Can't create callee derivative

function f
    input Real u;
    output Real y;
    external "C" y = f(u);
end f;

model NonDifferentiable
    Real x;
    Real y;
equation
    der(x) = y;
    x = f(time - 1);
end NonDifferentiable;
