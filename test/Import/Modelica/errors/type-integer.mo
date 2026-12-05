// RUN: not marco -mc1 %s -emit-mlir-modelica -o - 2>&1 | FileCheck %s

// CHECK: error: unknown class 'Int'
// CHECK-SAME: ; did you mean 'Integer'?
// CHECK-NOT: {{[0-9]}}: error:

function Foo
    output Int y;
algorithm
    y := 0;
end Foo;
