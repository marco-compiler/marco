// RUN: marco -mc1 %s -emit-mlir-modelica -o - | FileCheck %s

// CHECK-LABEL: modelica.model @Test
// CHECK:       modelica.component @x : @Real -> tensor<3x!modelica.real> {
// CHECK-NEXT:      %[[first:.*]] = modelica.constant #modelica<int 1>
// CHECK-NEXT:      %[[second:.*]] = modelica.constant #modelica<real 2.000000e+00>
// CHECK-NEXT:      %[[third:.*]] = modelica.constant #modelica<int 3>
// CHECK-NEXT:      %[[array:.*]] = modelica.array %[[first]], %[[second]], %[[third]] : (!modelica.int, !modelica.real, !modelica.int) -> tensor<3x!modelica.real>
// CHECK-NEXT:      modelica.bind %[[array]]
// CHECK-NEXT:  } dims [3]

model Test
	Real[3] x = {1, 2.0, 3};
equation
end Test;
