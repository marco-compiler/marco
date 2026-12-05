// RUN: marco -mc1 %s -emit-mlir-modelica -o - | FileCheck %s

// CHECK-LABEL: modelica.function @foo
// CHECK: %{{.*}} = modelica.symmetric %{{.*}} : (tensor<?x?x!modelica.int>) -> tensor<?x?x!modelica.int>

function foo
    input Integer[:,:] x;
    output Integer[:,:] y;
algorithm
    y := symmetric(x);
end foo;
