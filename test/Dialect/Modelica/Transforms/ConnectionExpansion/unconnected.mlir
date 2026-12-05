// RUN: marco-opt %s --modelica-connection-expansion | FileCheck %s

// COM: Unconnected flow variables are set to zero, also in the absence of
// COM: connect-equations.
// COM:
// COM: connector Pin
// COM:   Real v;
// COM:   flow Real i;
// COM: end Pin;
// COM: model TwoPin
// COM:   Pin p, n;
// COM: end TwoPin;
// COM: model Unconnected
// COM:   TwoPin r[3];
// COM: end Unconnected;

// CHECK:       modelica.model @Unconnected
// CHECK:           modelica.equations {
// CHECK-NEXT:          modelica.for_equation %[[k:.*]] : !modelica.int in {
// CHECK-NEXT:              %[[from:.*]] = modelica.constant #modelica<int 0>
// CHECK-NEXT:              %[[to:.*]] = modelica.constant #modelica<int 2>
// CHECK-NEXT:              %[[range:.*]] = modelica.range %[[from]] to %[[to]] {{.*}} -> tensor<3x!modelica.int>
// CHECK-NEXT:              modelica.yield %[[range]]
// CHECK-NEXT:          } do {
// CHECK-NEXT:              modelica.equation {
// CHECK-NEXT:                  %[[r:.*]] = modelica.ref @r
// CHECK-NEXT:                  %[[rk:.*]] = modelica.subscript %[[r]][%[[k]]]
// CHECK-NEXT:                  %[[p:.*]] = modelica.member %[[rk]], @p
// CHECK-NEXT:                  %[[i:.*]] = modelica.member %[[p]], @i
// CHECK-NEXT:                  %[[zero:.*]] = modelica.constant #modelica<real 0.000000e+00>
// CHECK-NEXT:                  %[[LHS_SIDE:.*]] = modelica.equation_side %[[i]]
// CHECK-NEXT:                  %[[RHS_SIDE:.*]] = modelica.equation_side %[[zero]]
// CHECK-NEXT:                  modelica.equation_sides %[[LHS_SIDE]], %[[RHS_SIDE]]
// CHECK-NEXT:              }
// CHECK-NEXT:          }
// CHECK-NEXT:          modelica.for_equation %[[k:.*]] : !modelica.int in {
// CHECK-NEXT:              %[[from:.*]] = modelica.constant #modelica<int 0>
// CHECK-NEXT:              %[[to:.*]] = modelica.constant #modelica<int 2>
// CHECK-NEXT:              %[[range:.*]] = modelica.range %[[from]] to %[[to]] {{.*}} -> tensor<3x!modelica.int>
// CHECK-NEXT:              modelica.yield %[[range]]
// CHECK-NEXT:          } do {
// CHECK-NEXT:              modelica.equation {
// CHECK-NEXT:                  %[[r:.*]] = modelica.ref @r
// CHECK-NEXT:                  %[[rk:.*]] = modelica.subscript %[[r]][%[[k]]]
// CHECK-NEXT:                  %[[n:.*]] = modelica.member %[[rk]], @n
// CHECK-NEXT:                  %[[i:.*]] = modelica.member %[[n]], @i
// CHECK-NEXT:                  %[[zero:.*]] = modelica.constant #modelica<real 0.000000e+00>
// CHECK-NEXT:                  %[[LHS_SIDE:.*]] = modelica.equation_side %[[i]]
// CHECK-NEXT:                  %[[RHS_SIDE:.*]] = modelica.equation_side %[[zero]]
// CHECK-NEXT:                  modelica.equation_sides %[[LHS_SIDE]], %[[RHS_SIDE]]
// CHECK-NEXT:              }
// CHECK-NEXT:          }
// CHECK-NEXT:      }

module {
  modelica.model @Unconnected {
    modelica.instance @r : tensor<3x!modelica.object<@TwoPin>> {
      modelica.instance connector @p : !modelica.object<@Pin> {
        modelica.variable @v : !modelica.real
        modelica.variable flow @i : !modelica.real
      }
      modelica.instance connector @n : !modelica.object<@Pin> {
        modelica.variable @v : !modelica.real
        modelica.variable flow @i : !modelica.real
      }
    }
  }
}
