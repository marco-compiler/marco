// RUN: marco -mc1 %s -emit-mlir-modelica -o - | FileCheck %s

// CHECK-LABEL: modelica.function @Test
// CHECK:       modelica.algorithm {
// CHECK-NEXT:  modelica.if {
// CHECK-NEXT:      %[[x:.*]] = modelica.ref @x
// CHECK-NEXT:      %[[constant:.*]] = modelica.constant #modelica<int 0>
// CHECK-NEXT:      %[[condition:.*]] = modelica.eq %[[x]], %[[constant]]
// CHECK-NEXT:      modelica.yield %[[condition]]
// CHECK-NEXT:  } then {
// CHECK-NEXT:      modelica.assignment {
// CHECK-NEXT:          %[[y:.*]] = modelica.ref @y
// CHECK-NEXT:          %[[value:.*]] = modelica.constant #modelica<int 1>
// CHECK-NEXT:          modelica.assignment_sides %[[y]] = %[[value]]
// CHECK-NEXT:      }
// CHECK-NEXT:  } else {
// CHECK-NEXT:      modelica.assignment {
// CHECK-NEXT:          %[[y:.*]] = modelica.ref @y
// CHECK-NEXT:          %[[value:.*]] = modelica.constant #modelica<int 2>
// CHECK-NEXT:          modelica.assignment_sides %[[y]] = %[[value]]
// CHECK-NEXT:      }
// CHECK-NEXT:  }

function Test
    input Real x;
    output Real y;
algorithm
    if x == 0 then
        y := 1;
    else
        y := 2;
    end if;
end Test;
