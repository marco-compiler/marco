// RUN: marco -mc1 %s -emit-mlir-modelica -o - | FileCheck %s

// CHECK-LABEL: modelica.function @Integers
// CHECK: %{{.*}} = modelica.pow %{{.*}}, %{{.*}} : (tensor<3x3x!modelica.int>, !modelica.int) -> tensor<3x3x!modelica.int>

function Integers
    input Integer[3,3] x;
    input Integer y;
    output Integer[3,3] z;
algorithm
    z := x ^ y;
end Integers;

// CHECK-LABEL: modelica.function @RealInteger
// CHECK: %{{.*}} = modelica.pow %{{.*}}, %{{.*}} : (tensor<3x3x!modelica.real>, !modelica.int) -> tensor<3x3x!modelica.real>

function RealInteger
    input Real[3,3] x;
    input Integer y;
    output Real[3,3] z;
algorithm
    z := x ^ y;
end RealInteger;
