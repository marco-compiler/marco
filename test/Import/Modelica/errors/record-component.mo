// RUN: not marco -mc1 %s -emit-mlir-modelica -o - 2>&1 | FileCheck %s

// CHECK: error: unknown component 'y' of class 'R1'
// CHECK-NOT: did you mean
// CHECK-NOT: {{[0-9]}}: error:

record R1
    Real x;
end R1;

function Foo
    input R1 r1;
    output Real x;
algorithm
    x := r1.y;
end Foo;
