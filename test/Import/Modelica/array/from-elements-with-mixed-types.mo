// RUN: marco -mc1 %s -emit-mlir-modelica -o - | FileCheck %s

// CHECK-LABEL: modelica.function @foo
// CHECK:       modelica.assignment {
// CHECK-NEXT:      %[[x:.*]] = modelica.ref @x : tensor<5x!modelica.real>
// CHECK-NEXT:      %[[e0:.*]] = modelica.constant #modelica<real 1.000000e+00>
// CHECK-NEXT:      %[[e1:.*]] = modelica.constant #modelica<int 2>
// CHECK-NEXT:      %[[e2:.*]] = modelica.constant #modelica<real 3.000000e+00>
// CHECK-NEXT:      %[[e3:.*]] = modelica.constant #modelica<int 4>
// CHECK-NEXT:      %[[e4:.*]] = modelica.constant #modelica<real 5.000000e+00>
// CHECK-NEXT:      %[[array:.*]] = modelica.array %[[e0]], %[[e1]], %[[e2]], %[[e3]], %[[e4]] : (!modelica.real, !modelica.int, !modelica.real, !modelica.int, !modelica.real) -> tensor<5x!modelica.real>
// CHECK-NEXT:      modelica.assignment_sides %[[x]] = %[[array]]

function foo
  output Real[5] x;
algorithm
  x := {1.0, 2, 3.0, 4, 5.0};
end foo;
