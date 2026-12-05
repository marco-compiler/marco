// RUN: marco-opt %s --convert-modelica-to-bmodelica | FileCheck %s

// COM: For-statements over Real ranges iterate over the elements of the range.

// CHECK-LABEL: bmodelica.function @RealRange
// CHECK:       %[[values:.*]] = bmodelica.constant #bmodelica.dense_real<[1.000000e+00, 1.500000e+00, 2.000000e+00]>
// CHECK:       bmodelica.for condition {
// CHECK:       } body {
// CHECK-NEXT:      %[[index:.*]] = bmodelica.array.load
// CHECK-NEXT:      %[[x:.*]] = bmodelica.tensor.extract %[[values]][%[[index]]]
// CHECK:           bmodelica.variable.set @s, %{{.*}}
// CHECK:       } step {

modelica.function @RealRange {
  modelica.variable output @s : !modelica.real
  modelica.algorithm {
    modelica.for %x : !modelica.real in {
      %0 = modelica.constant #modelica<real 1.0> : !modelica.real
      %1 = modelica.constant #modelica<real 2.0> : !modelica.real
      %2 = modelica.constant #modelica<real 0.5> : !modelica.real
      %3 = modelica.range %0 to %1 step %2 : (!modelica.real, !modelica.real, !modelica.real) -> tensor<?x!modelica.real>
      modelica.yield %3 : tensor<?x!modelica.real>
    } do {
      modelica.assignment {
        %s = modelica.ref @s : !modelica.real
        %s2 = modelica.ref @s : !modelica.real
        %0 = modelica.add %s2, %x : (!modelica.real, !modelica.real) -> !modelica.real
        modelica.assignment_sides %s = %0 : !modelica.real = !modelica.real
      }
    }
  }
}
