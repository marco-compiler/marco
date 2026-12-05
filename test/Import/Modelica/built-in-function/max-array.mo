// RUN: marco -mc1 %s -emit-mlir-modelica -o - | FileCheck %s

// CHECK-LABEL: modelica.function @foo
// CHECK: %{{.*}} = modelica.array_reduce max %{{.*}} : (tensor<?x?x!modelica.real>) -> !modelica.real

function foo
    input Real[:,:] x;
    output Real y;
algorithm
    y := max(x);
end foo;
