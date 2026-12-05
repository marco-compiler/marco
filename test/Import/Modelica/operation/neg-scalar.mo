// RUN: marco -mc1 %s -emit-mlir-modelica -o - | FileCheck %s

// CHECK-LABEL: modelica.function @Integers
// CHECK: %{{.*}} = modelica.neg %{{.*}} : (!modelica.int) -> !modelica.int

function Integers
    input Integer x;
    output Integer y;
algorithm
    y := -x;
end Integers;

// CHECK-LABEL: modelica.function @Reals
// CHECK: %{{.*}} = modelica.neg %{{.*}} : (!modelica.real) -> !modelica.real

function Reals
    input Real x;
    output Real y;
algorithm
    y := -x;
end Reals;
