// RUN: marco -mc1 %s -emit-mlir-modelica -o - | FileCheck %s

// CHECK-LABEL: modelica.model @Test
// CHECK:       modelica.component @x : @Real -> tensor<3x!modelica.real> {
// CHECK:           %[[range:.*]] = modelica.range %{{.*}} to %{{.*}} : (!modelica.int, !modelica.int) -> tensor<3x!modelica.int>
// CHECK-NEXT:      %[[array:.*]] = modelica.array_for (%{{.*}} in %[[range]] : tensor<3x!modelica.int>) -> tensor<3x!modelica.int> {
// CHECK-NEXT:          %[[value:.*]] = modelica.constant #modelica<int 1234>
// CHECK-NEXT:          modelica.yield %[[value]]
// CHECK-NEXT:      }
// CHECK-NEXT:      modelica.bind %[[array]]
// CHECK-NEXT:  } dims [3]

model Test
	Real[3] x = {1234 for i in 1:3};
equation
end Test;
