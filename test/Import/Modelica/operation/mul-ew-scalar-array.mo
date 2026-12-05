// RUN: marco -mc1 %s -emit-mlir-modelica -o - | FileCheck %s

// CHECK-LABEL: modelica.function @Integers
// CHECK: %{{.*}} = modelica.mul_ew %{{.*}}, %{{.*}} : (!modelica.int, tensor<3x5x!modelica.int>) -> tensor<3x5x!modelica.int>

function Integers
    input Integer x;
    input Integer[3,5] y;
    output Integer[3,5] z;
algorithm
    z := x .* y;
end Integers;

// CHECK-LABEL: modelica.function @Reals
// CHECK: %{{.*}} = modelica.mul_ew %{{.*}}, %{{.*}} : (!modelica.real, tensor<3x5x!modelica.real>) -> tensor<3x5x!modelica.real>

function Reals
    input Real x;
    input Real[3,5] y;
    output Real[3,5] z;
algorithm
    z := x .* y;
end Reals;

// CHECK-LABEL: modelica.function @IntegerReal
// CHECK: %{{.*}} = modelica.mul_ew %{{.*}}, %{{.*}} : (!modelica.int, tensor<3x5x!modelica.real>) -> tensor<3x5x!modelica.real>

function IntegerReal
    input Integer x;
    input Real[3,5] y;
    output Real[3,5] z;
algorithm
    z := x .* y;
end IntegerReal;

// CHECK-LABEL: modelica.function @RealInteger
// CHECK: %{{.*}} = modelica.mul_ew %{{.*}}, %{{.*}} : (!modelica.real, tensor<3x5x!modelica.int>) -> tensor<3x5x!modelica.real>

function RealInteger
    input Real x;
    input Integer[3,5] y;
    output Real[3,5] z;
algorithm
    z := x .* y;
end RealInteger;
