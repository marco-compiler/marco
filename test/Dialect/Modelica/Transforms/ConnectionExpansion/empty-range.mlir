// RUN: marco-opt %s --modelica-connection-expansion | FileCheck %s

// COM: Connect-equations within for-equations with empty ranges connect
// COM: nothing: only the unconnected flow variables are set to zero.
// COM:
// COM: model EmptyRange
// COM:   TwoPin r[2];
// COM: equation
// COM:   for k in 1:0 loop
// COM:     connect(r[k].n, r[k + 1].p);
// COM:   end for;
// COM: end EmptyRange;

// CHECK:       modelica.model @EmptyRange
// CHECK-NOT:       modelica.connect
// CHECK:           modelica.equations {
// CHECK-NEXT:      }
// CHECK-NEXT:      modelica.equations {
// CHECK-NEXT:          modelica.for_equation %[[k:.*]] : !modelica.int in {
// CHECK-NEXT:              %[[from:.*]] = modelica.constant #modelica<int 0>
// CHECK-NEXT:              %[[to:.*]] = modelica.constant #modelica<int 1>
// CHECK-NEXT:              %[[range:.*]] = modelica.range %[[from]] to %[[to]] {{.*}} -> tensor<2x!modelica.int>
// CHECK-NEXT:              modelica.yield %[[range]]
// CHECK-NEXT:          } do {
// CHECK-NEXT:              modelica.equation {
// CHECK-NEXT:                  %[[r:.*]] = modelica.ref @r
// CHECK-NEXT:                  %[[rk:.*]] = modelica.subscript %[[r]][%[[k]]]
// CHECK-NEXT:                  %[[pin:.*]] = modelica.member %[[rk]], @p
// CHECK-NEXT:                  %[[i:.*]] = modelica.member %[[pin]], @i
// CHECK-NEXT:                  %[[zero:.*]] = modelica.constant #modelica<real 0.000000e+00>
// CHECK-NEXT:                  %[[LHS_SIDE:.*]] = modelica.equation_side %[[i]]
// CHECK-NEXT:                  %[[RHS_SIDE:.*]] = modelica.equation_side %[[zero]]
// CHECK-NEXT:                  modelica.equation_sides %[[LHS_SIDE]], %[[RHS_SIDE]]
// CHECK-NEXT:              }
// CHECK-NEXT:          }
// CHECK-NEXT:          modelica.for_equation %[[k:.*]] : !modelica.int in {
// CHECK-NEXT:              %[[from:.*]] = modelica.constant #modelica<int 0>
// CHECK-NEXT:              %[[to:.*]] = modelica.constant #modelica<int 1>
// CHECK-NEXT:              %[[range:.*]] = modelica.range %[[from]] to %[[to]] {{.*}} -> tensor<2x!modelica.int>
// CHECK-NEXT:              modelica.yield %[[range]]
// CHECK-NEXT:          } do {
// CHECK-NEXT:              modelica.equation {
// CHECK-NEXT:                  %[[r:.*]] = modelica.ref @r
// CHECK-NEXT:                  %[[rk:.*]] = modelica.subscript %[[r]][%[[k]]]
// CHECK-NEXT:                  %[[pin:.*]] = modelica.member %[[rk]], @n
// CHECK-NEXT:                  %[[i:.*]] = modelica.member %[[pin]], @i
// CHECK-NEXT:                  %[[zero:.*]] = modelica.constant #modelica<real 0.000000e+00>
// CHECK-NEXT:                  %[[LHS_SIDE:.*]] = modelica.equation_side %[[i]]
// CHECK-NEXT:                  %[[RHS_SIDE:.*]] = modelica.equation_side %[[zero]]
// CHECK-NEXT:                  modelica.equation_sides %[[LHS_SIDE]], %[[RHS_SIDE]]
// CHECK-NEXT:              }
// CHECK-NEXT:          }
// CHECK-NEXT:      }
// CHECK-NEXT:  }

module {
  modelica.model @EmptyRange {
    modelica.instance @r : tensor<2x!modelica.object<@TwoPin>> {
      modelica.instance connector @p : !modelica.object<@Pin> {
        modelica.variable @v : !modelica.real
        modelica.variable flow @i : !modelica.real
      }
      modelica.instance connector @n : !modelica.object<@Pin> {
        modelica.variable @v : !modelica.real
        modelica.variable flow @i : !modelica.real
      }
    }
    modelica.equations {
      modelica.for_equation %arg0 : !modelica.int in {
        %0 = modelica.constant #modelica<int 0> : !modelica.int
        %1 = modelica.constant #modelica<int -1> : !modelica.int
        %2 = modelica.range %0 to %1 : (!modelica.int, !modelica.int) -> tensor<0x!modelica.int>
        modelica.yield %2 : tensor<0x!modelica.int>
      } do {
        modelica.connect {
          %0 = modelica.ref @r : tensor<2x!modelica.object<@TwoPin>>
          %1 = modelica.subscript %0[%arg0] : (tensor<2x!modelica.object<@TwoPin>>, !modelica.int) -> !modelica.object<@TwoPin>
          %2 = modelica.member %1, @n : (!modelica.object<@TwoPin>) -> !modelica.object<@Pin>
          %3 = modelica.ref @r : tensor<2x!modelica.object<@TwoPin>>
          %4 = modelica.constant #modelica<int 1> : !modelica.int
          %5 = modelica.add %arg0, %4 : (!modelica.int, !modelica.int) -> !modelica.int
          %6 = modelica.subscript %3[%5] : (tensor<2x!modelica.object<@TwoPin>>, !modelica.int) -> !modelica.object<@TwoPin>
          %7 = modelica.member %6, @p : (!modelica.object<@TwoPin>) -> !modelica.object<@Pin>
          modelica.yield %2, %7 : !modelica.object<@Pin>, !modelica.object<@Pin>
        }
      }
    }
  }
}
