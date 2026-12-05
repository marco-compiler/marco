// RUN: marco -mc1 %s -emit-mlir-modelica -o - | FileCheck %s

// CHECK-LABEL: modelica.function @foo
// CHECK: %{{.*}} = modelica.integer %{{.*}} : (!modelica.real) -> !modelica.int

function foo
    input Real x;
    output Real y;
algorithm
    y := integer(x);
end foo;
