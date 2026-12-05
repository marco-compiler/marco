// RUN: not marco -mc1 %s -emit-mlir-modelica -o - 2>&1 | FileCheck %s

// CHECK: error: unknown function 'sinx'
// CHECK-SAME: ; did you mean 'sin'?
// CHECK-NOT: {{[0-9]}}: error:

function Foo
    input Real x;
    output Real y;
algorithm
    y := sinx(x);
end Foo;
