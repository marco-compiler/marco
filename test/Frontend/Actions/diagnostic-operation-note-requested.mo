// RUN: not marco -mc1 -emit-llvm --model=OutOfBounds -o /dev/null %s -mmlir --mlir-print-op-on-diagnostic 2>&1 | FileCheck %s

// COM: The operations are printed within the diagnostics of the Modelica
// COM: inputs when requested.

// CHECK: error: 'bmodelica.tensor.extract' op out of bounds access
// CHECK-NEXT: x[5] = 1;
// CHECK-NEXT: ^
// CHECK-NEXT: note: see current operation

model OutOfBounds
    Real x[3];
equation
    x[1] = 1;
    x[2] = 1;
    x[5] = 1;
end OutOfBounds;
