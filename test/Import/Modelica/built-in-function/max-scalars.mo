// RUN: marco -mc1 %s -emit-mlir-modelica -o - | FileCheck %s

// CHECK-LABEL: modelica.function @foo
// CHECK: %{{.*}} = modelica.max %{{.*}}, %{{.*}} : (!modelica.real, !modelica.real) -> !modelica.real

function foo
    input Real x;
    input Real y;
    output Real z;
algorithm
    z := max(x, y);
end foo;
