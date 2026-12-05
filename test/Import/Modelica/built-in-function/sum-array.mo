// RUN: marco -mc1 %s -emit-mlir-modelica -o - | FileCheck %s

// CHECK-LABEL: modelica.function @foo
// CHECK: %{{.*}} = modelica.array_reduce sum %{{.*}} : (tensor<?x!modelica.int>) -> !modelica.int

function foo
    input Integer[:] x;
    output Integer y;
algorithm
    y := sum(x);
end foo;
