// RUN: not marco -mc1 %s -emit-mlir-modelica -o - 2>&1 | FileCheck %s

// CHECK: error: unknown class 'R2'
// CHECK-SAME: ; did you mean 'R1'?
// CHECK-NOT: {{[0-9]}}: error:

record R1
end R1;

function Foo
    R2 r2;
end Foo;
