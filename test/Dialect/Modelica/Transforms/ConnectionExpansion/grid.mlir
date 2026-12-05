// RUN: marco-opt %s --modelica-connection-expansion | FileCheck %s

// COM: Connections of multidimensional arrays of instances are grouped into
// COM: nested for-equations.
// COM:
// COM: model Grid
// COM:   TwoPin g[3, 2];
// COM: equation
// COM:   for i in 1:2 loop
// COM:     for j in 1:2 loop
// COM:       connect(g[i, j].n, g[i + 1, j].p);
// COM:     end for;
// COM:   end for;
// COM: end Grid;

// CHECK-NOT:   modelica.connect
// CHECK:           modelica.equations {
// CHECK:           modelica.equations {

// COM: Potential variables.
// CHECK-NEXT:          modelica.for_equation %[[k:.*]] : !modelica.int in {
// CHECK-NEXT:              %[[from:.*]] = modelica.constant #modelica<int 1>
// CHECK-NEXT:              %[[to:.*]] = modelica.constant #modelica<int 2>
// CHECK-NEXT:              %[[range:.*]] = modelica.range %[[from]] to %[[to]] {{.*}} -> tensor<2x!modelica.int>
// CHECK-NEXT:              modelica.yield %[[range]]
// CHECK-NEXT:          } do {
// CHECK-NEXT:              modelica.for_equation %[[j:.*]] : !modelica.int in {
// CHECK-NEXT:                  %[[from:.*]] = modelica.constant #modelica<int 0>
// CHECK-NEXT:                  %[[to:.*]] = modelica.constant #modelica<int 1>
// CHECK-NEXT:                  %[[range:.*]] = modelica.range %[[from]] to %[[to]] {{.*}} -> tensor<2x!modelica.int>
// CHECK-NEXT:                  modelica.yield %[[range]]
// CHECK-NEXT:              } do {
// CHECK-NEXT:                  modelica.equation {
// CHECK-NEXT:                      %[[ag:.*]] = modelica.ref @g
// CHECK-NEXT:                      %[[agx:.*]] = modelica.subscript %[[ag]][%[[k]], %[[j]]]
// CHECK-NEXT:                      %[[aconn:.*]] = modelica.member %[[agx]], @p
// CHECK-NEXT:                      %[[av:.*]] = modelica.member %[[aconn]], @v
// CHECK-NEXT:                      %[[minusOne:.*]] = modelica.constant #modelica<int -1>
// CHECK-NEXT:                      %[[previous:.*]] = modelica.add %[[k]], %[[minusOne]]
// CHECK-NEXT:                      %[[bg:.*]] = modelica.ref @g
// CHECK-NEXT:                      %[[bgx:.*]] = modelica.subscript %[[bg]][%[[previous]], %[[j]]]
// CHECK-NEXT:                      %[[bconn:.*]] = modelica.member %[[bgx]], @n
// CHECK-NEXT:                      %[[bv:.*]] = modelica.member %[[bconn]], @v
// CHECK-NEXT:                      %[[LHS_SIDE:.*]] = modelica.equation_side %[[av]]
// CHECK-NEXT:                      %[[RHS_SIDE:.*]] = modelica.equation_side %[[bv]]
// CHECK-NEXT:                      modelica.equation_sides %[[LHS_SIDE]], %[[RHS_SIDE]]
// CHECK-NEXT:                  }
// CHECK-NEXT:              }
// CHECK-NEXT:          }

// COM: Flow variables.
// CHECK-NEXT:          modelica.for_equation %[[k:.*]] : !modelica.int in {
// CHECK-NEXT:              %[[from:.*]] = modelica.constant #modelica<int 1>
// CHECK-NEXT:              %[[to:.*]] = modelica.constant #modelica<int 2>
// CHECK-NEXT:              %[[range:.*]] = modelica.range %[[from]] to %[[to]] {{.*}} -> tensor<2x!modelica.int>
// CHECK-NEXT:              modelica.yield %[[range]]
// CHECK-NEXT:          } do {
// CHECK-NEXT:              modelica.for_equation %[[j:.*]] : !modelica.int in {
// CHECK-NEXT:                  %[[from:.*]] = modelica.constant #modelica<int 0>
// CHECK-NEXT:                  %[[to:.*]] = modelica.constant #modelica<int 1>
// CHECK-NEXT:                  %[[range:.*]] = modelica.range %[[from]] to %[[to]] {{.*}} -> tensor<2x!modelica.int>
// CHECK-NEXT:                  modelica.yield %[[range]]
// CHECK-NEXT:              } do {
// CHECK-NEXT:                  modelica.equation {
// CHECK-NEXT:                      %[[ag:.*]] = modelica.ref @g
// CHECK-NEXT:                      %[[agx:.*]] = modelica.subscript %[[ag]][%[[k]], %[[j]]]
// CHECK-NEXT:                      %[[aconn:.*]] = modelica.member %[[agx]], @p
// CHECK-NEXT:                      %[[ai:.*]] = modelica.member %[[aconn]], @i
// CHECK-NEXT:                      %[[minusOne:.*]] = modelica.constant #modelica<int -1>
// CHECK-NEXT:                      %[[previous:.*]] = modelica.add %[[k]], %[[minusOne]]
// CHECK-NEXT:                      %[[bg:.*]] = modelica.ref @g
// CHECK-NEXT:                      %[[bgx:.*]] = modelica.subscript %[[bg]][%[[previous]], %[[j]]]
// CHECK-NEXT:                      %[[bconn:.*]] = modelica.member %[[bgx]], @n
// CHECK-NEXT:                      %[[bi:.*]] = modelica.member %[[bconn]], @i
// CHECK-NEXT:                      %[[sum:.*]] = modelica.add %[[ai]], %[[bi]]
// CHECK-NEXT:                      %[[zero:.*]] = modelica.constant #modelica<real 0.000000e+00>
// CHECK-NEXT:                      %[[LHS_SIDE:.*]] = modelica.equation_side %[[sum]]
// CHECK-NEXT:                      %[[RHS_SIDE:.*]] = modelica.equation_side %[[zero]]
// CHECK-NEXT:                      modelica.equation_sides %[[LHS_SIDE]], %[[RHS_SIDE]]
// CHECK-NEXT:                  }
// CHECK-NEXT:              }
// CHECK-NEXT:          }

// COM: Unconnected flow variables of the first and last rows.
// CHECK-NEXT:          modelica.for_equation %[[j:.*]] : !modelica.int in {
// CHECK-NEXT:              %[[from:.*]] = modelica.constant #modelica<int 0>
// CHECK-NEXT:              %[[to:.*]] = modelica.constant #modelica<int 1>
// CHECK-NEXT:              %[[range:.*]] = modelica.range %[[from]] to %[[to]] {{.*}} -> tensor<2x!modelica.int>
// CHECK-NEXT:              modelica.yield %[[range]]
// CHECK-NEXT:          } do {
// CHECK-NEXT:              modelica.equation {
// CHECK-NEXT:                  %[[row:.*]] = modelica.constant #modelica<int 0>
// CHECK-NEXT:                  %[[g:.*]] = modelica.ref @g
// CHECK-NEXT:                  %[[gx:.*]] = modelica.subscript %[[g]][%[[row]], %[[j]]]
// CHECK-NEXT:                  %[[conn:.*]] = modelica.member %[[gx]], @p
// CHECK-NEXT:                  %[[i:.*]] = modelica.member %[[conn]], @i
// CHECK-NEXT:                  %[[zero:.*]] = modelica.constant #modelica<real 0.000000e+00>
// CHECK-NEXT:                  %[[LHS_SIDE:.*]] = modelica.equation_side %[[i]]
// CHECK-NEXT:                  %[[RHS_SIDE:.*]] = modelica.equation_side %[[zero]]
// CHECK-NEXT:                  modelica.equation_sides %[[LHS_SIDE]], %[[RHS_SIDE]]
// CHECK-NEXT:              }
// CHECK-NEXT:          }
// CHECK-NEXT:          modelica.for_equation %[[j:.*]] : !modelica.int in {
// CHECK-NEXT:              %[[from:.*]] = modelica.constant #modelica<int 0>
// CHECK-NEXT:              %[[to:.*]] = modelica.constant #modelica<int 1>
// CHECK-NEXT:              %[[range:.*]] = modelica.range %[[from]] to %[[to]] {{.*}} -> tensor<2x!modelica.int>
// CHECK-NEXT:              modelica.yield %[[range]]
// CHECK-NEXT:          } do {
// CHECK-NEXT:              modelica.equation {
// CHECK-NEXT:                  %[[row:.*]] = modelica.constant #modelica<int 2>
// CHECK-NEXT:                  %[[g:.*]] = modelica.ref @g
// CHECK-NEXT:                  %[[gx:.*]] = modelica.subscript %[[g]][%[[row]], %[[j]]]
// CHECK-NEXT:                  %[[conn:.*]] = modelica.member %[[gx]], @n
// CHECK-NEXT:                  %[[i:.*]] = modelica.member %[[conn]], @i
// CHECK-NEXT:                  %[[zero:.*]] = modelica.constant #modelica<real 0.000000e+00>
// CHECK-NEXT:                  %[[LHS_SIDE:.*]] = modelica.equation_side %[[i]]
// CHECK-NEXT:                  %[[RHS_SIDE:.*]] = modelica.equation_side %[[zero]]
// CHECK-NEXT:                  modelica.equation_sides %[[LHS_SIDE]], %[[RHS_SIDE]]
// CHECK-NEXT:              }
// CHECK-NEXT:          }
// CHECK-NEXT:      }

module {
  modelica.model @Grid {
    modelica.instance @g : tensor<3x2x!modelica.object<@TwoPin>> {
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
        modelica.for_equation %arg1 : !modelica.int in {
          %0 = modelica.constant #modelica<int 0> : !modelica.int
          %1 = modelica.constant #modelica<int 1> : !modelica.int
          %2 = modelica.range %0 to %1 : (!modelica.int, !modelica.int) -> tensor<2x!modelica.int>
          modelica.yield %2 : tensor<2x!modelica.int>
        } do {
          modelica.connect {
            %0 = modelica.ref @g : tensor<3x2x!modelica.object<@TwoPin>>
            %1 = modelica.subscript %0[%arg0, %arg1] : (tensor<3x2x!modelica.object<@TwoPin>>, !modelica.int, !modelica.int) -> !modelica.object<@TwoPin>
            %2 = modelica.member %1, @n : (!modelica.object<@TwoPin>) -> !modelica.object<@Pin>
            %3 = modelica.ref @g : tensor<3x2x!modelica.object<@TwoPin>>
            %4 = modelica.constant #modelica<int 1> : !modelica.int
            %5 = modelica.add %arg0, %4 : (!modelica.int, !modelica.int) -> !modelica.int
            %6 = modelica.subscript %3[%5, %arg1] : (tensor<3x2x!modelica.object<@TwoPin>>, !modelica.int, !modelica.int) -> !modelica.object<@TwoPin>
            %7 = modelica.member %6, @p : (!modelica.object<@TwoPin>) -> !modelica.object<@Pin>
            modelica.yield %2, %7 : !modelica.object<@Pin>, !modelica.object<@Pin>
          }
        }
      }
      modelica.for_equation %arg0 : !modelica.int in {
        %0 = modelica.constant #modelica<int 0> : !modelica.int
        %1 = modelica.constant #modelica<int 2> : !modelica.int
        %2 = modelica.range %0 to %1 : (!modelica.int, !modelica.int) -> tensor<3x!modelica.int>
        modelica.yield %2 : tensor<3x!modelica.int>
      } do {
        modelica.for_equation %arg1 : !modelica.int in {
          %0 = modelica.constant #modelica<int 0> : !modelica.int
          %1 = modelica.constant #modelica<int 1> : !modelica.int
          %2 = modelica.range %0 to %1 : (!modelica.int, !modelica.int) -> tensor<2x!modelica.int>
          modelica.yield %2 : tensor<2x!modelica.int>
        } do {
          modelica.equation {
            %0 = modelica.ref @g : tensor<3x2x!modelica.object<@TwoPin>>
            %1 = modelica.subscript %0[%arg0, %arg1] : (tensor<3x2x!modelica.object<@TwoPin>>, !modelica.int, !modelica.int) -> !modelica.object<@TwoPin>
            %2 = modelica.member %1, @p : (!modelica.object<@TwoPin>) -> !modelica.object<@Pin>
            %3 = modelica.member %2, @i : (!modelica.object<@Pin>) -> !modelica.real
            %4 = modelica.ref @g : tensor<3x2x!modelica.object<@TwoPin>>
            %5 = modelica.subscript %4[%arg0, %arg1] : (tensor<3x2x!modelica.object<@TwoPin>>, !modelica.int, !modelica.int) -> !modelica.object<@TwoPin>
            %6 = modelica.member %5, @n : (!modelica.object<@TwoPin>) -> !modelica.object<@Pin>
            %7 = modelica.member %6, @i : (!modelica.object<@Pin>) -> !modelica.real
            %8 = modelica.add %3, %7 : (!modelica.real, !modelica.real) -> !modelica.real
            %9 = modelica.constant #modelica<int 0> : !modelica.int
            %lhs = modelica.equation_side %8 : tuple<!modelica.real>
            %rhs = modelica.equation_side %9 : tuple<!modelica.int>
            modelica.equation_sides %lhs, %rhs : tuple<!modelica.real>, tuple<!modelica.int>
          }
        }
      }
    }
  }
}
