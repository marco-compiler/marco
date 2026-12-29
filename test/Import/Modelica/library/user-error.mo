// RUN: not marco -emit-mlir-bmodelica --model=M --modelica-path=%S/Inputs/first -o - %s 2>&1 | FileCheck %s

// COM: The classes of the user are checked even if they are not needed.

// CHECK: error: unknown function 'missingFunction'

function f
    input Real u;
    output Real y;
algorithm
    y := missingFunction(u);
end f;

model M
    Real x = Lib.Constants.pi;
end M;
