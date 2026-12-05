// RUN: marco -mc1 %s -emit-mlir-modelica -o - | FileCheck %s

// CHECK-LABEL: modelica.function @Integers
// CHECK: %{{.*}} = modelica.neg %{{.*}} : (tensor<3x5x!modelica.int>) -> tensor<3x5x!modelica.int>

function Integers
    input Integer[3,5] x;
    output Integer[3,5] y;
algorithm
    y := -x;
end Integers;

// CHECK-LABEL: modelica.function @Reals
// CHECK: %{{.*}} = modelica.neg %{{.*}} : (tensor<3x5x!modelica.real>) -> tensor<3x5x!modelica.real>

function Reals
    input Real[3,5] x;
    output Real[3,5] y;
algorithm
    y := -x;
end Reals;
