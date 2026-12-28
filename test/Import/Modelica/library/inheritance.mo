// RUN: marco -emit-mlir-bmodelica --model=M --modelica-path=%S/Inputs/first -o - %s | FileCheck %s

// CHECK: bmodelica.model @M
// CHECK-DAG: bmodelica.variable @k
// CHECK-DAG: bmodelica.variable @component.x

model M
    extends Lib.Nested.Base;
end M;
