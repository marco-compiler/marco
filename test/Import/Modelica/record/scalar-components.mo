// RUN: marco -mc1 %s -emit-mlir-modelica -o - | FileCheck %s

// CHECK-LABEL: modelica.record @Test
// CHECK-NEXT:  modelica.component @x : @Boolean -> !modelica.bool
// CHECK-NEXT:  modelica.component @y : @Integer -> !modelica.int
// CHECK-NEXT:  modelica.component @z : @Real -> !modelica.real

record Test
    Boolean x;
    Integer y;
    Real z;
end Test;
