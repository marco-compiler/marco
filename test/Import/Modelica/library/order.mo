// RUN: marco -emit-mlir-bmodelica --model=M --modelica-path=%S/Inputs/second --modelica-path=%S/Inputs/first -o - %s | FileCheck %s

// COM: The first library being found is used.

// CHECK: real 2.000000e+01

model M
    Real x;
equation
    x = Lib.c;
end M;
