// RUN: marco -mc1 %s -emit-mlir-modelica -o - | FileCheck %s

// CHECK-LABEL: modelica.function @foo
// CHECK:       modelica.assignment {
// CHECK-NEXT:      %[[x:.*]] = modelica.ref @x : tensor<5x!modelica.int>
// CHECK-NEXT:      %[[e0:.*]] = modelica.constant #modelica<int 1>
// CHECK-NEXT:      %[[e1:.*]] = modelica.constant #modelica<int 2>
// CHECK-NEXT:      %[[e2:.*]] = modelica.constant #modelica<int 3>
// CHECK-NEXT:      %[[e3:.*]] = modelica.constant #modelica<int 4>
// CHECK-NEXT:      %[[e4:.*]] = modelica.constant #modelica<int 5>
// CHECK-NEXT:      %[[array:.*]] = modelica.array %[[e0]], %[[e1]], %[[e2]], %[[e3]], %[[e4]] : (!modelica.int, !modelica.int, !modelica.int, !modelica.int, !modelica.int) -> tensor<5x!modelica.int>
// CHECK-NEXT:      modelica.assignment_sides %[[x]] = %[[array]]

function foo
  output Integer[5] x;
algorithm
  x := {1, 2, 3, 4, 5};
end foo;
