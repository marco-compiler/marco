// RUN: marco-opt %s --modelica-connection-expansion | FileCheck %s

// COM: The same connectors are connected both as inside and as outside
// COM: connectors. The inside and outside elements of a flow variable belong to
// COM: different connection sets, the outside ones being taken negatively,
// COM: while the potential variables are equated only once.
// COM:
// COM: connector Pin
// COM:   Real v;
// COM:   flow Real i;
// COM: end Pin;
// COM: model Inner
// COM:   Pin p, n;
// COM: equation
// COM:   connect(p, n);
// COM: end Inner;
// COM: model InsideOutside
// COM:   Inner c[3];
// COM: equation
// COM:   for k in 1:2 loop
// COM:     connect(c[k].n, c[k + 1].p);
// COM:   end for;
// COM: end InsideOutside;

// CHECK-NOT:   modelica.connect
// CHECK:           modelica.equations {
// CHECK-NEXT:      }
// CHECK-NEXT:      modelica.equations {

// COM: Potential variables: five equations among the six elements.
// CHECK-NEXT:          modelica.for_equation %[[k:.*]] : !modelica.int in {
// CHECK-NEXT:              %[[from:.*]] = modelica.constant #modelica<int 1>
// CHECK-NEXT:              %[[to:.*]] = modelica.constant #modelica<int 2>
// CHECK-NEXT:              %[[range:.*]] = modelica.range %[[from]] to %[[to]] {{.*}} -> tensor<2x!modelica.int>
// CHECK-NEXT:              modelica.yield %[[range]]
// CHECK-NEXT:          } do {
// CHECK-NEXT:              modelica.equation {
// CHECK-NEXT:                  %[[c:.*]] = modelica.ref @c
// CHECK-NEXT:                  %[[ck:.*]] = modelica.subscript %[[c]][%[[k]]]
// CHECK-NEXT:                  %[[pin:.*]] = modelica.member %[[ck]], @p
// CHECK-NEXT:                  %[[lhs:.*]] = modelica.member %[[pin]], @v
// CHECK-NEXT:                  %[[minusOne:.*]] = modelica.constant #modelica<int -1>
// CHECK-NEXT:                  %[[previous:.*]] = modelica.add %[[k]], %[[minusOne]]
// CHECK-NEXT:                  %[[c:.*]] = modelica.ref @c
// CHECK-NEXT:                  %[[cprevious:.*]] = modelica.subscript %[[c]][%[[previous]]]
// CHECK-NEXT:                  %[[pin:.*]] = modelica.member %[[cprevious]], @n
// CHECK-NEXT:                  %[[rhs:.*]] = modelica.member %[[pin]], @v
// CHECK-NEXT:                  %[[LHS_SIDE:.*]] = modelica.equation_side %[[lhs]]
// CHECK-NEXT:                  %[[RHS_SIDE:.*]] = modelica.equation_side %[[rhs]]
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
// CHECK-NEXT:                  %[[c:.*]] = modelica.ref @c
// CHECK-NEXT:                  %[[ck:.*]] = modelica.subscript %[[c]][%[[k]]]
// CHECK-NEXT:                  %[[pin:.*]] = modelica.member %[[ck]], @n
// CHECK-NEXT:                  %[[lhs:.*]] = modelica.member %[[pin]], @v
// CHECK-NEXT:                  %[[c:.*]] = modelica.ref @c
// CHECK-NEXT:                  %[[ck:.*]] = modelica.subscript %[[c]][%[[k]]]
// CHECK-NEXT:                  %[[pin:.*]] = modelica.member %[[ck]], @p
// CHECK-NEXT:                  %[[rhs:.*]] = modelica.member %[[pin]], @v
// CHECK-NEXT:                  %[[LHS_SIDE:.*]] = modelica.equation_side %[[lhs]]
// CHECK-NEXT:                  %[[RHS_SIDE:.*]] = modelica.equation_side %[[rhs]]
// CHECK-NEXT:                  modelica.equation_sides %[[LHS_SIDE]], %[[RHS_SIDE]]
// CHECK-NEXT:              }
// CHECK-NEXT:          }

// COM: Flow variables of the inside connectors.
// CHECK-NEXT:          modelica.for_equation %[[k:.*]] : !modelica.int in {
// CHECK-NEXT:              %[[from:.*]] = modelica.constant #modelica<int 1>
// CHECK-NEXT:              %[[to:.*]] = modelica.constant #modelica<int 2>
// CHECK-NEXT:              %[[range:.*]] = modelica.range %[[from]] to %[[to]] {{.*}} -> tensor<2x!modelica.int>
// CHECK-NEXT:              modelica.yield %[[range]]
// CHECK-NEXT:          } do {
// CHECK-NEXT:              modelica.equation {
// CHECK-NEXT:                  %[[c:.*]] = modelica.ref @c
// CHECK-NEXT:                  %[[ck:.*]] = modelica.subscript %[[c]][%[[k]]]
// CHECK-NEXT:                  %[[pin:.*]] = modelica.member %[[ck]], @p
// CHECK-NEXT:                  %[[lhs:.*]] = modelica.member %[[pin]], @i
// CHECK-NEXT:                  %[[minusOne:.*]] = modelica.constant #modelica<int -1>
// CHECK-NEXT:                  %[[previous:.*]] = modelica.add %[[k]], %[[minusOne]]
// CHECK-NEXT:                  %[[c:.*]] = modelica.ref @c
// CHECK-NEXT:                  %[[cprevious:.*]] = modelica.subscript %[[c]][%[[previous]]]
// CHECK-NEXT:                  %[[pin:.*]] = modelica.member %[[cprevious]], @n
// CHECK-NEXT:                  %[[rhs:.*]] = modelica.member %[[pin]], @i
// CHECK-NEXT:                  %[[sum:.*]] = modelica.add %[[lhs]], %[[rhs]]
// CHECK-NEXT:                  %[[zero:.*]] = modelica.constant #modelica<real 0.000000e+00>
// CHECK-NEXT:                  %[[LHS_SIDE:.*]] = modelica.equation_side %[[sum]]
// CHECK-NEXT:                  %[[RHS_SIDE:.*]] = modelica.equation_side %[[zero]]
// CHECK-NEXT:                  modelica.equation_sides %[[LHS_SIDE]], %[[RHS_SIDE]]
// CHECK-NEXT:              }
// CHECK-NEXT:          }
// CHECK-NEXT:          modelica.equation {
// CHECK-NEXT:              %[[index:.*]] = modelica.constant #modelica<int 0>
// CHECK-NEXT:              %[[c:.*]] = modelica.ref @c
// CHECK-NEXT:              %[[cindex:.*]] = modelica.subscript %[[c]][%[[index]]]
// CHECK-NEXT:              %[[pin:.*]] = modelica.member %[[cindex]], @p
// CHECK-NEXT:              %[[i:.*]] = modelica.member %[[pin]], @i
// CHECK-NEXT:              %[[zero:.*]] = modelica.constant #modelica<real 0.000000e+00>
// CHECK-NEXT:              %[[LHS_SIDE:.*]] = modelica.equation_side %[[i]]
// CHECK-NEXT:              %[[RHS_SIDE:.*]] = modelica.equation_side %[[zero]]
// CHECK-NEXT:              modelica.equation_sides %[[LHS_SIDE]], %[[RHS_SIDE]]
// CHECK-NEXT:          }
// CHECK-NEXT:          modelica.equation {
// CHECK-NEXT:              %[[index:.*]] = modelica.constant #modelica<int 2>
// CHECK-NEXT:              %[[c:.*]] = modelica.ref @c
// CHECK-NEXT:              %[[cindex:.*]] = modelica.subscript %[[c]][%[[index]]]
// CHECK-NEXT:              %[[pin:.*]] = modelica.member %[[cindex]], @n
// CHECK-NEXT:              %[[i:.*]] = modelica.member %[[pin]], @i
// CHECK-NEXT:              %[[zero:.*]] = modelica.constant #modelica<real 0.000000e+00>
// CHECK-NEXT:              %[[LHS_SIDE:.*]] = modelica.equation_side %[[i]]
// CHECK-NEXT:              %[[RHS_SIDE:.*]] = modelica.equation_side %[[zero]]
// CHECK-NEXT:              modelica.equation_sides %[[LHS_SIDE]], %[[RHS_SIDE]]
// CHECK-NEXT:          }

// COM: Flow variables of the outside connectors.
// CHECK-NEXT:          modelica.for_equation %[[k:.*]] : !modelica.int in {
// CHECK-NEXT:              %[[from:.*]] = modelica.constant #modelica<int 0>
// CHECK-NEXT:              %[[to:.*]] = modelica.constant #modelica<int 2>
// CHECK-NEXT:              %[[range:.*]] = modelica.range %[[from]] to %[[to]] {{.*}} -> tensor<3x!modelica.int>
// CHECK-NEXT:              modelica.yield %[[range]]
// CHECK-NEXT:          } do {
// CHECK-NEXT:              modelica.equation {
// CHECK-NEXT:                  %[[c:.*]] = modelica.ref @c
// CHECK-NEXT:                  %[[ck:.*]] = modelica.subscript %[[c]][%[[k]]]
// CHECK-NEXT:                  %[[pin:.*]] = modelica.member %[[ck]], @p
// CHECK-NEXT:                  %[[pi:.*]] = modelica.member %[[pin]], @i
// CHECK-NEXT:                  %[[neg:.*]] = modelica.neg %[[pi]]
// CHECK-NEXT:                  %[[c:.*]] = modelica.ref @c
// CHECK-NEXT:                  %[[ck:.*]] = modelica.subscript %[[c]][%[[k]]]
// CHECK-NEXT:                  %[[pin:.*]] = modelica.member %[[ck]], @n
// CHECK-NEXT:                  %[[ni:.*]] = modelica.member %[[pin]], @i
// CHECK-NEXT:                  %[[diff:.*]] = modelica.sub %[[neg]], %[[ni]]
// CHECK-NEXT:                  %[[zero:.*]] = modelica.constant #modelica<real 0.000000e+00>
// CHECK-NEXT:                  %[[LHS_SIDE:.*]] = modelica.equation_side %[[diff]]
// CHECK-NEXT:                  %[[RHS_SIDE:.*]] = modelica.equation_side %[[zero]]
// CHECK-NEXT:                  modelica.equation_sides %[[LHS_SIDE]], %[[RHS_SIDE]]
// CHECK-NEXT:              }
// CHECK-NEXT:          }
// CHECK-NEXT:      }

module {
  modelica.model @InsideOutside {
    modelica.instance @c : tensor<3x!modelica.object<@Inner>> {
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
        %1 = modelica.constant #modelica<int 1> : !modelica.int
        %2 = modelica.range %0 to %1 : (!modelica.int, !modelica.int) -> tensor<2x!modelica.int>
        modelica.yield %2 : tensor<2x!modelica.int>
      } do {
        modelica.connect {
          %0 = modelica.ref @c : tensor<3x!modelica.object<@Inner>>
          %1 = modelica.subscript %0[%arg0] : (tensor<3x!modelica.object<@Inner>>, !modelica.int) -> !modelica.object<@Inner>
          %2 = modelica.member %1, @n : (!modelica.object<@Inner>) -> !modelica.object<@Pin>
          %3 = modelica.ref @c : tensor<3x!modelica.object<@Inner>>
          %4 = modelica.constant #modelica<int 1> : !modelica.int
          %5 = modelica.add %arg0, %4 : (!modelica.int, !modelica.int) -> !modelica.int
          %6 = modelica.subscript %3[%5] : (tensor<3x!modelica.object<@Inner>>, !modelica.int) -> !modelica.object<@Inner>
          %7 = modelica.member %6, @p : (!modelica.object<@Inner>) -> !modelica.object<@Pin>
          modelica.yield %2, %7 : !modelica.object<@Pin>, !modelica.object<@Pin>
        }
      }
      modelica.for_equation %arg0 : !modelica.int in {
        %0 = modelica.constant #modelica<int 0> : !modelica.int
        %1 = modelica.constant #modelica<int 2> : !modelica.int
        %2 = modelica.range %0 to %1 : (!modelica.int, !modelica.int) -> tensor<3x!modelica.int>
        modelica.yield %2 : tensor<3x!modelica.int>
      } do {
        modelica.connect {
          %0 = modelica.ref @c : tensor<3x!modelica.object<@Inner>>
          %1 = modelica.subscript %0[%arg0] : (tensor<3x!modelica.object<@Inner>>, !modelica.int) -> !modelica.object<@Inner>
          %2 = modelica.member %1, @p : (!modelica.object<@Inner>) -> !modelica.object<@Pin>
          %3 = modelica.ref @c : tensor<3x!modelica.object<@Inner>>
          %4 = modelica.subscript %3[%arg0] : (tensor<3x!modelica.object<@Inner>>, !modelica.int) -> !modelica.object<@Inner>
          %5 = modelica.member %4, @n : (!modelica.object<@Inner>) -> !modelica.object<@Pin>
          modelica.yield %2, %5 : !modelica.object<@Pin>, !modelica.object<@Pin>
        } {lhsOutside, rhsOutside}
      }
    }
  }
}
