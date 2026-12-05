// RUN: not marco -mc1 %s -emit-mlir-modelica -o - 2>&1 | FileCheck %s

// CHECK: error: unknown class 'Bool'
// CHECK-SAME: ; did you mean 'Boolean'?
// CHECK-NOT: {{[0-9]}}: error:

function Foo
    output Bool y;
algorithm
    y := 0;
end Foo;
