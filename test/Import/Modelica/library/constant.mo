// RUN: marco -emit-mlir-bmodelica --model=M --modelica-path=%S/Inputs/first -o - %s | FileCheck %s

// COM: Only the needed elements of the packages are lowered, so the errors
// COM: within the other ones don't affect the compilation.

// CHECK: bmodelica.model @M
// CHECK: real 3.14159

model M
    Real x;
equation
    x = Lib.Constants.pi;
end M;
