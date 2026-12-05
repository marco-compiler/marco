// RUN: marco -mc1 %s -emit-mlir-modelica -o - | FileCheck %s

// CHECK-LABEL: modelica.function @foo
// CHECK: %{{.*}} = modelica.log %{{.*}} : (!modelica.real) -> !modelica.real

function foo
    input Real x;
    output Real y;
algorithm
    y := log(x);
end foo;
