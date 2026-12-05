// RUN: marco -mc1 %s -emit-mlir-modelica -o - | FileCheck %s

// CHECK-LABEL: modelica.model @M
// CHECK:       modelica.component @r : @R -> !modelica.object<@M::@R> {
// CHECK-NEXT:      modelica.modify @x {
// CHECK-NEXT:          modelica.modify @start {
// CHECK-NEXT:              %[[x:.*]] = modelica.constant #modelica<real 1.000000e+00>
// CHECK-NEXT:              modelica.bind %[[x]]
// CHECK-NEXT:          }
// CHECK-NEXT:      }
// CHECK-NEXT:      modelica.modify @y {
// CHECK-NEXT:          modelica.modify @start {
// CHECK-NEXT:              %[[y:.*]] = modelica.constant #modelica<real 2.000000e+00>
// CHECK-NEXT:              modelica.bind %[[y]]

model M
  record R
    Real x;
    Real y;
  end R;

  R r(x(start = 1.0), y(start = 2.0));
end M;
