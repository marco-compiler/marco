// RUN: marco -mc1 %s -emit-mlir-modelica -o - | FileCheck %s

// CHECK-LABEL: modelica.function @Integers
// CHECK: %{{.*}} = modelica.mul %{{.*}}, %{{.*}} : (tensor<3x5x!modelica.int>, tensor<5x4x!modelica.int>) -> tensor<3x4x!modelica.int>

function Integers
    input Integer[3,5] x;
    input Integer[5,4] y;
    output Integer[3,4] z;
algorithm
    z := x * y;
end Integers;

// CHECK-LABEL: modelica.function @Reals
// CHECK: %{{.*}} = modelica.mul %{{.*}}, %{{.*}} : (tensor<3x5x!modelica.real>, tensor<5x4x!modelica.real>) -> tensor<3x4x!modelica.real>

function Reals
    input Real[3,5] x;
    input Real[5,4] y;
    output Real[3,4] z;
algorithm
    z := x * y;
end Reals;

// CHECK-LABEL: modelica.function @IntegerReal
// CHECK: %{{.*}} = modelica.mul %{{.*}}, %{{.*}} : (tensor<3x5x!modelica.int>, tensor<5x4x!modelica.real>) -> tensor<3x4x!modelica.real>

function IntegerReal
    input Integer[3,5] x;
    input Real[5,4] y;
    output Real[3,4] z;
algorithm
    z := x * y;
end IntegerReal;

// CHECK-LABEL: modelica.function @RealInteger
// CHECK: %{{.*}} = modelica.mul %{{.*}}, %{{.*}} : (tensor<3x5x!modelica.real>, tensor<5x4x!modelica.int>) -> tensor<3x4x!modelica.real>

function RealInteger
    input Real[3,5] x;
    input Integer[5,4] y;
    output Real[3,4] z;
algorithm
    z := x * y;
end RealInteger;
