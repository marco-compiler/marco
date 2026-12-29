// RUN: marco -emit-mlir-bmodelica --model=M --modelica-path=%S/Inputs/second -o - %s | FileCheck %s

// COM: Without requirements, the most recent version is used.

// CHECK: real 1.100000e+02

model M
    Real x;
equation
    x = Other.c;
end M;
