// RUN: marco -mc1 %s -emit-mlir-modelica -o - | FileCheck %s

// CHECK-LABEL: modelica.model @M1
// CHECK:       modelica.equation {
// CHECK-NEXT:      %[[x:.*]] = modelica.ref @x
// CHECK-NEXT:      %[[time:.*]] = modelica.time
// CHECK-NEXT:      %[[threshold:.*]] = modelica.constant #modelica<real 5.000000e-01>
// CHECK-NEXT:      %[[condition:.*]] = modelica.gt %[[time]], %[[threshold]]
// CHECK-NEXT:      %[[value:.*]] = modelica.if_expr %[[condition]] : !modelica.int {
// CHECK-NEXT:          %[[true:.*]] = modelica.constant #modelica<int 1>
// CHECK-NEXT:          modelica.yield %[[true]]
// CHECK-NEXT:      } else {
// CHECK-NEXT:          %[[false:.*]] = modelica.constant #modelica<int 0>
// CHECK-NEXT:          modelica.yield %[[false]]
// CHECK-NEXT:      }
// CHECK-NEXT:      %[[lhs:.*]] = modelica.equation_side %[[x]]
// CHECK-NEXT:      %[[rhs:.*]] = modelica.equation_side %[[value]]
// CHECK-NEXT:      modelica.equation_sides %[[lhs]], %[[rhs]]

model M1
	Real x;
equation
   x = if time > 0.5 then 1 else 0;
end M1;
