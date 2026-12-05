// RUN: marco -mc1 %s -emit-mlir-modelica -o - | FileCheck %s

// CHECK:       modelica.model @Test {
// CHECK-NEXT:  }

model Test
end Test;
