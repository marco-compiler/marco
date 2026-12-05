// RUN: marco -mc1 %s -emit-mlir-modelica -o - | FileCheck %s

// CHECK:       modelica.record @Test {
// CHECK-NEXT:  }

record Test
end Test;
