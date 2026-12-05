// RUN: marco -mc1 %s -emit-mlir-modelica -o - | FileCheck %s

// CHECK-LABEL: modelica.model @Test
// CHECK-NEXT:  modelica.component parameter @n : @Integer -> !modelica.int

model Test
    parameter Integer n;
end Test;
