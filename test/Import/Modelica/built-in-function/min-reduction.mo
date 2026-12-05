// RUN: marco -mc1 %s -emit-mlir-modelica -o - | FileCheck %s

// CHECK-LABEL: modelica.function @foo
// CHECK: %{{.*}} = modelica.reduction min (%{{.*}} in %{{.*}} : tensor<3x!modelica.int>, %{{.*}} in %{{.*}} : tensor<2x!modelica.int>) -> !modelica.real

function foo
    input Real[9,6] x;
    output Real y;
algorithm
    y := min(x[i,j] for i in 1:3:9, j in 4:2:6);
end foo;
