// RUN: marco -mc1 %s -emit-mlir-modelica -o - | FileCheck %s

// CHECK-LABEL: modelica.record @Test
// CHECK-NEXT:  modelica.component @x : @Boolean -> tensor<3x!modelica.bool> dims [3]
// CHECK-NEXT:  modelica.component @y : @Integer -> tensor<4x!modelica.int> dims [4]
// CHECK-NEXT:  modelica.component @z : @Real -> tensor<5x!modelica.real> dims [5]

record Test
    Boolean[3] x;
    Integer[4] y;
    Real[5] z;
end Test;
