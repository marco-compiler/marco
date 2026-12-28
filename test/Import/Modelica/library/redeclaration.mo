// RUN: marco -emit-mlir-bmodelica --model=M --modelica-path=%S/Inputs/first -o - %s | FileCheck %s

// CHECK: bmodelica.model @M
// CHECK-NOT: @component.x
// CHECK: bmodelica.variable @component.y

model M
    extends Lib.Nested.Base(redeclare model Component = Lib.Nested.Second);
end M;
