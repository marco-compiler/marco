// RUN: marco -mc1 %s -emit-mlir-modelica -o - | FileCheck %s

// CHECK-LABEL: modelica.function @foo
// CHECK: %{{.*}} = modelica.sign %{{.*}} : (!modelica.real) -> !modelica.int

function foo
    input Real x;
    output Real y;
algorithm
    y := sign(x);
end foo;
