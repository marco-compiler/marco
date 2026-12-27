// RUN: not marco -mc1 -emit-llvm --model=OutOfBounds -o /dev/null %s 2>&1 | FileCheck %s --implicit-check-not="see current operation"

// COM: The operations are not printed within the diagnostics of the Modelica
// COM: inputs, as they refer to an IR the user has not written.

// CHECK: error: 'bmodelica.tensor.extract' op out of bounds access

model OutOfBounds
    Real x[3];
equation
    x[1] = 1;
    x[2] = 1;
    x[5] = 1;
end OutOfBounds;
