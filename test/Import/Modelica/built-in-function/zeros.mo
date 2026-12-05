// RUN: marco -mc1 %s -emit-mlir-modelica -o - | FileCheck %s

// CHECK-LABEL: modelica.function @foo
// CHECK: %{{.*}} = modelica.zeros %{{.*}}, %{{.*}} : (!modelica.int, !modelica.int) -> tensor<?x?x!modelica.int>

function foo
    input Integer n1;
    input Integer n2;
    output Integer[:,:] y;
algorithm
    y := zeros(n1, n2);
end foo;
