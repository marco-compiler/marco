// RUN: not marco -emit-mlir-bmodelica --model=M --modelica-path=%S/Inputs/first -o - %s 2>&1 | FileCheck %s

// COM: The errors within the needed elements are reported.

// CHECK: package.mo:4:{{.*}}: error: unknown function 'missingFunction'
// CHECK-NOT: package.mo:{{.*}} error

model M
    Real x = Lib.Constants.invalid;
end M;
