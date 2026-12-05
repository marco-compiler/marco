// RUN: marco -mc1 %s -emit-mlir-modelica -o - | FileCheck %s

// CHECK-LABEL: modelica.function @foo
// CHECK: %{{.*}} = modelica.atan2 %{{.*}}, %{{.*}} : (!modelica.real, !modelica.real) -> !modelica.real

function foo
    input Real y;
    input Real x;
    output Real z;
algorithm
    z := atan2(y, x);
end foo;
