// RUN: marco -mc1 %s -emit-mlir-modelica -o - | FileCheck %s

// CHECK-LABEL: modelica.function @sizeArray
// CHECK: %{{.*}} = modelica.size %{{.*}} : (tensor<?x?x!modelica.real>) -> tensor<2x!modelica.int>

function sizeArray
    input Real[:,:] x;
    output Integer[2] y;
algorithm
    y := size(x);
end sizeArray;

// CHECK-LABEL: modelica.function @sizeDimension
// CHECK: %{{.*}} = modelica.size %{{.*}}, %{{.*}} : (tensor<?x?x!modelica.real>, !modelica.int) -> !modelica.int

function sizeDimension
    input Real[:,:] x;
    input Integer n;
    output Integer y;
algorithm
    y := size(x, n);
end sizeDimension;
