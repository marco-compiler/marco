// RUN: marco -mc1 %s -emit-mlir-modelica -o - | FileCheck %s

// CHECK-LABEL: modelica.model @Test
// CHECK:       modelica.component @x : @Integer -> !modelica.int {
// CHECK-NEXT:      %[[value:.*]] = modelica.constant #modelica<int 5>
// CHECK-NEXT:      modelica.bind %[[value]]
// CHECK-NEXT:  }

model Test
    Integer x = 5;
end Test;
