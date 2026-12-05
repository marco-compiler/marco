// RUN: marco-opt %s --modelica-connection-expansion | FileCheck %s

// COM: Long chain of components: the connection sets and their equations are
// COM: computed without enumerating the elements of the arrays, and the
// COM: equations are emitted as for-equations. The only equations outside
// COM: for-equations are the ones of the unconnected flow variables at the two
// COM: ends of the chain. The chain has 100000 components rather than a
// COM: million, as the assertions of the index sets in the debug builds check
// COM: each of their elements.
// COM:
// COM: model Scaling
// COM:   TwoPin r[100000];
// COM: equation
// COM:   for k in 1:99999 loop
// COM:     connect(r[k].n, r[k + 1].p);
// COM:   end for;
// COM: end Scaling;

// CHECK-NOT:   modelica.connect
// CHECK:           modelica.equations {
// CHECK-NEXT:      }
// CHECK-NEXT:      modelica.equations {

// COM: Potential variables.
// CHECK-NEXT:          modelica.for_equation %[[k:.*]] : !modelica.int in {
// CHECK-NEXT:              %[[from:.*]] = modelica.constant #modelica<int 1>
// CHECK-NEXT:              %[[to:.*]] = modelica.constant #modelica<int 99999>
// CHECK-NEXT:              %[[range:.*]] = modelica.range %[[from]] to %[[to]] {{.*}} -> tensor<99999x!modelica.int>
// CHECK-NEXT:              modelica.yield %[[range]]
// CHECK-NEXT:          } do {
// CHECK-NEXT:              modelica.equation {
// CHECK-NEXT:                  %[[r:.*]] = modelica.ref @r
// CHECK-NEXT:                  %[[rk:.*]] = modelica.subscript %[[r]][%[[k]]]
// CHECK-NEXT:                  %[[pin:.*]] = modelica.member %[[rk]], @p
// CHECK-NEXT:                  %[[lhs:.*]] = modelica.member %[[pin]], @v
// CHECK-NEXT:                  %[[minusOne:.*]] = modelica.constant #modelica<int -1>
// CHECK-NEXT:                  %[[previous:.*]] = modelica.add %[[k]], %[[minusOne]]
// CHECK-NEXT:                  %[[r:.*]] = modelica.ref @r
// CHECK-NEXT:                  %[[rprevious:.*]] = modelica.subscript %[[r]][%[[previous]]]
// CHECK-NEXT:                  %[[pin:.*]] = modelica.member %[[rprevious]], @n
// CHECK-NEXT:                  %[[rhs:.*]] = modelica.member %[[pin]], @v
// CHECK-NEXT:                  %[[LHS_SIDE:.*]] = modelica.equation_side %[[lhs]]
// CHECK-NEXT:                  %[[RHS_SIDE:.*]] = modelica.equation_side %[[rhs]]
// CHECK-NEXT:                  modelica.equation_sides %[[LHS_SIDE]], %[[RHS_SIDE]]
// CHECK-NEXT:              }
// CHECK-NEXT:          }

// COM: Flow variables.
// CHECK-NEXT:          modelica.for_equation %[[k:.*]] : !modelica.int in {
// CHECK-NEXT:              %[[from:.*]] = modelica.constant #modelica<int 1>
// CHECK-NEXT:              %[[to:.*]] = modelica.constant #modelica<int 99999>
// CHECK-NEXT:              %[[range:.*]] = modelica.range %[[from]] to %[[to]] {{.*}} -> tensor<99999x!modelica.int>
// CHECK-NEXT:              modelica.yield %[[range]]
// CHECK-NEXT:          } do {
// CHECK-NEXT:              modelica.equation {
// CHECK-NEXT:                  %[[r:.*]] = modelica.ref @r
// CHECK-NEXT:                  %[[rk:.*]] = modelica.subscript %[[r]][%[[k]]]
// CHECK-NEXT:                  %[[pin:.*]] = modelica.member %[[rk]], @p
// CHECK-NEXT:                  %[[lhs:.*]] = modelica.member %[[pin]], @i
// CHECK-NEXT:                  %[[minusOne:.*]] = modelica.constant #modelica<int -1>
// CHECK-NEXT:                  %[[previous:.*]] = modelica.add %[[k]], %[[minusOne]]
// CHECK-NEXT:                  %[[r:.*]] = modelica.ref @r
// CHECK-NEXT:                  %[[rprevious:.*]] = modelica.subscript %[[r]][%[[previous]]]
// CHECK-NEXT:                  %[[pin:.*]] = modelica.member %[[rprevious]], @n
// CHECK-NEXT:                  %[[rhs:.*]] = modelica.member %[[pin]], @i
// CHECK-NEXT:                  %[[sum:.*]] = modelica.add %[[lhs]], %[[rhs]]
// CHECK-NEXT:                  %[[zero:.*]] = modelica.constant #modelica<real 0.000000e+00>
// CHECK-NEXT:                  %[[LHS_SIDE:.*]] = modelica.equation_side %[[sum]]
// CHECK-NEXT:                  %[[RHS_SIDE:.*]] = modelica.equation_side %[[zero]]
// CHECK-NEXT:                  modelica.equation_sides %[[LHS_SIDE]], %[[RHS_SIDE]]
// CHECK-NEXT:              }
// CHECK-NEXT:          }

// COM: Unconnected flow variables at the ends of the chain.
// CHECK-NEXT:          modelica.equation {
// CHECK-NEXT:              %[[index:.*]] = modelica.constant #modelica<int 0>
// CHECK-NEXT:              %[[r:.*]] = modelica.ref @r
// CHECK-NEXT:              %[[rindex:.*]] = modelica.subscript %[[r]][%[[index]]]
// CHECK-NEXT:              %[[pin:.*]] = modelica.member %[[rindex]], @p
// CHECK-NEXT:              %[[i:.*]] = modelica.member %[[pin]], @i
// CHECK-NEXT:              %[[zero:.*]] = modelica.constant #modelica<real 0.000000e+00>
// CHECK-NEXT:              %[[LHS_SIDE:.*]] = modelica.equation_side %[[i]]
// CHECK-NEXT:              %[[RHS_SIDE:.*]] = modelica.equation_side %[[zero]]
// CHECK-NEXT:              modelica.equation_sides %[[LHS_SIDE]], %[[RHS_SIDE]]
// CHECK-NEXT:          }
// CHECK-NEXT:          modelica.equation {
// CHECK-NEXT:              %[[index:.*]] = modelica.constant #modelica<int 99999>
// CHECK-NEXT:              %[[r:.*]] = modelica.ref @r
// CHECK-NEXT:              %[[rindex:.*]] = modelica.subscript %[[r]][%[[index]]]
// CHECK-NEXT:              %[[pin:.*]] = modelica.member %[[rindex]], @n
// CHECK-NEXT:              %[[i:.*]] = modelica.member %[[pin]], @i
// CHECK-NEXT:              %[[zero:.*]] = modelica.constant #modelica<real 0.000000e+00>
// CHECK-NEXT:              %[[LHS_SIDE:.*]] = modelica.equation_side %[[i]]
// CHECK-NEXT:              %[[RHS_SIDE:.*]] = modelica.equation_side %[[zero]]
// CHECK-NEXT:              modelica.equation_sides %[[LHS_SIDE]], %[[RHS_SIDE]]
// CHECK-NEXT:          }
// CHECK-NEXT:      }
// CHECK-NEXT:  }

module {
  modelica.model @Scaling {
    modelica.instance @r : tensor<100000x!modelica.object<@TwoPin>> {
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
        %1 = modelica.constant #modelica<int 99998> : !modelica.int
        %2 = modelica.range %0 to %1 : (!modelica.int, !modelica.int) -> tensor<99999x!modelica.int>
        modelica.yield %2 : tensor<99999x!modelica.int>
      } do {
        modelica.connect {
          %0 = modelica.ref @r : tensor<100000x!modelica.object<@TwoPin>>
          %1 = modelica.subscript %0[%arg0] : (tensor<100000x!modelica.object<@TwoPin>>, !modelica.int) -> !modelica.object<@TwoPin>
          %2 = modelica.member %1, @n : (!modelica.object<@TwoPin>) -> !modelica.object<@Pin>
          %3 = modelica.ref @r : tensor<100000x!modelica.object<@TwoPin>>
          %4 = modelica.constant #modelica<int 1> : !modelica.int
          %5 = modelica.add %arg0, %4 : (!modelica.int, !modelica.int) -> !modelica.int
          %6 = modelica.subscript %3[%5] : (tensor<100000x!modelica.object<@TwoPin>>, !modelica.int) -> !modelica.object<@TwoPin>
          %7 = modelica.member %6, @p : (!modelica.object<@TwoPin>) -> !modelica.object<@Pin>
          modelica.yield %2, %7 : !modelica.object<@Pin>, !modelica.object<@Pin>
        }
      }
    }
  }
}
