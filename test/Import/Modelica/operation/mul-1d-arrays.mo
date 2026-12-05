// RUN: marco -mc1 %s -emit-mlir-modelica -o - | FileCheck %s

// CHECK-LABEL: modelica.function @Integers
// CHECK: %{{.*}} = modelica.mul %{{.*}}, %{{.*}} : (tensor<3x!modelica.int>, tensor<3x!modelica.int>) -> !modelica.int

function Integers
    input Integer[3] x;
    input Integer[3] y;
    output Integer z;
algorithm
    z := x * y;
end Integers;

// CHECK-LABEL: modelica.function @Reals
// CHECK: %{{.*}} = modelica.mul %{{.*}}, %{{.*}} : (tensor<3x!modelica.real>, tensor<3x!modelica.real>) -> !modelica.real

function Reals
    input Real[3] x;
    input Real[3] y;
    output Real z;
algorithm
    z := x * y;
end Reals;

// CHECK-LABEL: modelica.function @IntegerReal
// CHECK: %{{.*}} = modelica.mul %{{.*}}, %{{.*}} : (tensor<3x!modelica.int>, tensor<3x!modelica.real>) -> !modelica.real

function IntegerReal
    input Integer[3] x;
    input Real[3] y;
    output Real z;
algorithm
    z := x * y;
end IntegerReal;

// CHECK-LABEL: modelica.function @RealInteger
// CHECK: %{{.*}} = modelica.mul %{{.*}}, %{{.*}} : (tensor<3x!modelica.real>, tensor<3x!modelica.int>) -> !modelica.real

function RealInteger
    input Real[3] x;
    input Integer[3] y;
    output Real z;
algorithm
    z := x * y;
end RealInteger;
