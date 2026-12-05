// RUN: marco -mc1 %s -emit-mlir-modelica -o - | FileCheck %s

// CHECK-LABEL: modelica.model @Test
// CHECK-NEXT:  modelica.component constant @n : @Integer -> !modelica.int

model Test
    constant Integer n;
end Test;
