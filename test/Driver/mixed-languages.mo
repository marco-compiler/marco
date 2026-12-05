// RUN: echo "function f input Real a; output Real b; algorithm b := a; end f;" > %t.bmo
// RUN: marco -emit-mlir-bmodelica --model=M -o - %s %t.bmo | FileCheck %s

// COM: All the Modelica and Base Modelica files are processed together.

// CHECK-DAG: bmodelica.function @f
// CHECK-DAG: bmodelica.model @M

model M
    Real x;
equation
    x = 1;
end M;
