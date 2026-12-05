// RUN: marco -mc1 %s -emit-mlir-modelica -o - | FileCheck %s

// CHECK-LABEL: modelica.model @M
// CHECK:       modelica.component @r : @R -> tensor<3x!modelica.object<@M::@R>> {
// CHECK-NEXT:      modelica.modify @x {
// CHECK-NEXT:          modelica.modify @start {
// CHECK-NEXT:              %[[x0:.*]] = modelica.constant #modelica<real 1.000000e+00>
// CHECK-NEXT:              %[[x1:.*]] = modelica.constant #modelica<real 2.000000e+00>
// CHECK-NEXT:              %[[x2:.*]] = modelica.constant #modelica<real 3.000000e+00>
// CHECK-NEXT:              %[[x:.*]] = modelica.array %[[x0]], %[[x1]], %[[x2]]
// CHECK-NEXT:              modelica.bind %[[x]]
// CHECK-NEXT:          }
// CHECK-NEXT:      }
// CHECK-NEXT:      modelica.modify @y {
// CHECK-NEXT:          modelica.modify @start {
// CHECK-NEXT:              %[[y0:.*]] = modelica.constant #modelica<real 4.000000e+00>
// CHECK-NEXT:              %[[y1:.*]] = modelica.constant #modelica<real 5.000000e+00>
// CHECK-NEXT:              %[[y2:.*]] = modelica.constant #modelica<real 6.000000e+00>
// CHECK-NEXT:              %[[y:.*]] = modelica.array %[[y0]], %[[y1]], %[[y2]]
// CHECK-NEXT:              modelica.bind %[[y]]

model M
  record R
    Real x;
    Real y;
  end R;

  R[3] r(x(start = {1.0, 2.0, 3.0}), y(start = {4.0, 5.0, 6.0}));
end M;
