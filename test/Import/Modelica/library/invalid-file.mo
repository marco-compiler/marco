// RUN: not marco -emit-mlir-bmodelica --model=M --modelica-path=%S/Inputs/first -o - %s 2>&1 | FileCheck %s

// CHECK: Unused.mo:3:{{.*}} error

model M
    Lib.Unused x;
end M;
