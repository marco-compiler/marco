// RUN: marco -mc1 %s -emit-mlir-modelica -o - | FileCheck %s

// CHECK-LABEL: modelica.function @foo
// CHECK: %{{.*}} = modelica.identity %{{.*}} : (!modelica.int) -> tensor<?x?x!modelica.int>

function foo
    input Integer x;
    output Integer[:,:] y;
algorithm
    y := identity(x);
end foo;
