// RUN: marco -mc1 %s -emit-mlir-modelica -o - | FileCheck %s

// CHECK-LABEL: modelica.function @foo
// CHECK: %{{.*}} = modelica.ceil %{{.*}} : (!modelica.real) -> !modelica.real

function foo
    input Real x;
    output Real y;
algorithm
    y := ceil(x);
end foo;
