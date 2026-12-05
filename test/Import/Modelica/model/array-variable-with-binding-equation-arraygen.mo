// RUN: marco -mc1 %s -emit-mlir-modelica -o - | FileCheck %s

// CHECK-LABEL: modelica.model @Test
// CHECK:       modelica.component @x : @Real -> tensor<3x2x!modelica.real> {
// CHECK:           %[[range:.*]] = modelica.range %{{.*}} to %{{.*}} : (!modelica.int, !modelica.int) -> tensor<3x!modelica.int>
// CHECK-NEXT:      %[[array:.*]] = modelica.array_for (%{{.*}} in %[[range]] : tensor<3x!modelica.int>) -> tensor<3x2x!modelica.int> {
// CHECK-NEXT:          %[[first:.*]] = modelica.constant #modelica<int 1>
// CHECK-NEXT:          %[[second:.*]] = modelica.constant #modelica<int 2>
// CHECK-NEXT:          %[[element:.*]] = modelica.array %[[first]], %[[second]] : (!modelica.int, !modelica.int) -> tensor<2x!modelica.int>
// CHECK-NEXT:          modelica.yield %[[element]]
// CHECK-NEXT:      }
// CHECK-NEXT:      modelica.bind %[[array]]
// CHECK-NEXT:  } dims [3, 2]

model Test
	Real[3,2] x = {{1,2} for i in 1:3};
equation
end Test;
