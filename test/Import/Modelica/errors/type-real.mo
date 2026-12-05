// RUN: not marco -mc1 %s -emit-mlir-modelica -o - 2>&1 | FileCheck %s

// CHECK: error: unknown class 'Rea'
// CHECK-SAME: ; did you mean 'Real'?
// CHECK-NOT: {{[0-9]}}: error:

function Foo
    output Rea y;
algorithm
    y := 0;
end Foo;
