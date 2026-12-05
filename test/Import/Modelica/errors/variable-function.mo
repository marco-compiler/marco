// RUN: not marco -mc1 %s -emit-mlir-modelica -o - 2>&1 | FileCheck %s

// CHECK: error: unknown name 'x'
// CHECK-NOT: did you mean
// CHECK-NOT: {{[0-9]}}: error:

function Foo
    output Real y;
algorithm
    y := x;
end Foo;
