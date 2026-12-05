// RUN: marco -mc1 %s -emit-mlir-modelica -o - | FileCheck %s

// CHECK-LABEL: modelica.model @Test
// CHECK:       modelica.component @x : @Real -> !modelica.real {
// CHECK-NEXT:      modelica.modify @start {
// CHECK-NEXT:          %[[start:.*]] = modelica.constant #modelica<int 5>
// CHECK-NEXT:          modelica.bind %[[start]]
// CHECK-NEXT:      }
// CHECK-NEXT:      modelica.modify @fixed {
// CHECK-NEXT:          %[[fixed:.*]] = modelica.constant #modelica<bool false>
// CHECK-NEXT:          modelica.bind %[[fixed]]
// CHECK-NEXT:      }
// CHECK-NEXT:  }

model Test
    Real x(start = 5, fixed = false);
end Test;
