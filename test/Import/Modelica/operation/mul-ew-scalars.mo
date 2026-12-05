// RUN: marco -mc1 %s -emit-mlir-modelica -o - | FileCheck %s

// CHECK-LABEL: modelica.function @Integers
// CHECK: %{{.*}} = modelica.mul_ew %{{.*}}, %{{.*}} : (!modelica.int, !modelica.int) -> !modelica.int

function Integers
    input Integer x;
    input Integer y;
    output Integer z;
algorithm
    z := x .* y;
end Integers;

// CHECK-LABEL: modelica.function @Reals
// CHECK: %{{.*}} = modelica.mul_ew %{{.*}}, %{{.*}} : (!modelica.real, !modelica.real) -> !modelica.real

function Reals
    input Real x;
    input Real y;
    output Real z;
algorithm
    z := x .* y;
end Reals;

// CHECK-LABEL: modelica.function @IntegerReal
// CHECK: %{{.*}} = modelica.mul_ew %{{.*}}, %{{.*}} : (!modelica.int, !modelica.real) -> !modelica.real

function IntegerReal
    input Integer x;
    input Real y;
    output Real z;
algorithm
    z := x .* y;
end IntegerReal;

// CHECK-LABEL: modelica.function @RealInteger
// CHECK: %{{.*}} = modelica.mul_ew %{{.*}}, %{{.*}} : (!modelica.real, !modelica.int) -> !modelica.real

function RealInteger
    input Real x;
    input Integer y;
    output Real z;
algorithm
    z := x .* y;
end RealInteger;
