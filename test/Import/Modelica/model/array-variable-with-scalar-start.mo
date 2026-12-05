// RUN: marco -mc1 %s -emit-mlir-modelica -o - | FileCheck %s

// CHECK-LABEL: modelica.model @Test
// CHECK:       modelica.component @x : @Real -> tensor<3x!modelica.real> {
// CHECK-NEXT:      modelica.modify each @start {
// CHECK-NEXT:          %[[value:.*]] = modelica.constant #modelica<int 5>
// CHECK-NEXT:          modelica.bind %[[value]]
// CHECK-NEXT:      }
// CHECK-NEXT:  } dims [3]

model Test
    Real[3] x(each start = 5);
end Test;
