// RUN: marco-opt %s --modelica-connection-expansion | FileCheck %s

// COM: For-equations whose range depends on the iterators of the enclosing
// COM: ones. Only the elements of the lower triangle are connected.
// COM:
// COM: model Triangular
// COM:   C a[3, 3], b[3, 3];
// COM: equation
// COM:   for i in 1:3 loop
// COM:     for j in 1:i loop
// COM:       connect(a[i, j].p, b[i, j].p);
// COM:     end for;
// COM:   end for;
// COM: end Triangular;

// CHECK-NOT:   modelica.connect
// CHECK:           modelica.equations {
// CHECK-NEXT:      }
// CHECK-NEXT:      modelica.equations {

// COM: Potential variables of the lower triangle, one family per row.
// CHECK-NEXT:          modelica.equation {
// CHECK-NEXT:              %[[row:.*]] = modelica.constant #modelica<int 0>
// CHECK-NEXT:              %[[col:.*]] = modelica.constant #modelica<int 0>
// CHECK-NEXT:              %[[b:.*]] = modelica.ref @b
// CHECK-NEXT:              %[[bx:.*]] = modelica.subscript %[[b]][%[[row]], %[[col]]]
// CHECK-NEXT:              %[[bp:.*]] = modelica.member %[[bx]], @p
// CHECK-NEXT:              %[[bv:.*]] = modelica.member %[[bp]], @v
// CHECK-NEXT:              %[[row:.*]] = modelica.constant #modelica<int 0>
// CHECK-NEXT:              %[[col:.*]] = modelica.constant #modelica<int 0>
// CHECK-NEXT:              %[[a:.*]] = modelica.ref @a
// CHECK-NEXT:              %[[ax:.*]] = modelica.subscript %[[a]][%[[row]], %[[col]]]
// CHECK-NEXT:              %[[ap:.*]] = modelica.member %[[ax]], @p
// CHECK-NEXT:              %[[av:.*]] = modelica.member %[[ap]], @v
// CHECK-NEXT:              %[[LHS_SIDE:.*]] = modelica.equation_side %[[bv]]
// CHECK-NEXT:              %[[RHS_SIDE:.*]] = modelica.equation_side %[[av]]
// CHECK-NEXT:              modelica.equation_sides %[[LHS_SIDE]], %[[RHS_SIDE]]
// CHECK-NEXT:          }
// CHECK-NEXT:          modelica.for_equation %[[j:.*]] : !modelica.int in {
// CHECK-NEXT:              %[[from:.*]] = modelica.constant #modelica<int 0>
// CHECK-NEXT:              %[[to:.*]] = modelica.constant #modelica<int 1>
// CHECK-NEXT:              %[[range:.*]] = modelica.range %[[from]] to %[[to]] {{.*}} -> tensor<2x!modelica.int>
// CHECK-NEXT:              modelica.yield %[[range]]
// CHECK-NEXT:          } do {
// CHECK-NEXT:              modelica.equation {
// CHECK-NEXT:                  %[[row:.*]] = modelica.constant #modelica<int 1>
// CHECK-NEXT:                  %[[b:.*]] = modelica.ref @b
// CHECK-NEXT:                  %[[bx:.*]] = modelica.subscript %[[b]][%[[row]], %[[j]]]
// CHECK-NEXT:                  %[[bp:.*]] = modelica.member %[[bx]], @p
// CHECK-NEXT:                  %[[bv:.*]] = modelica.member %[[bp]], @v
// CHECK-NEXT:                  %[[row:.*]] = modelica.constant #modelica<int 1>
// CHECK-NEXT:                  %[[a:.*]] = modelica.ref @a
// CHECK-NEXT:                  %[[ax:.*]] = modelica.subscript %[[a]][%[[row]], %[[j]]]
// CHECK-NEXT:                  %[[ap:.*]] = modelica.member %[[ax]], @p
// CHECK-NEXT:                  %[[av:.*]] = modelica.member %[[ap]], @v
// CHECK-NEXT:                  %[[LHS_SIDE:.*]] = modelica.equation_side %[[bv]]
// CHECK-NEXT:                  %[[RHS_SIDE:.*]] = modelica.equation_side %[[av]]
// CHECK-NEXT:                  modelica.equation_sides %[[LHS_SIDE]], %[[RHS_SIDE]]
// CHECK-NEXT:              }
// CHECK-NEXT:          }
// CHECK-NEXT:          modelica.for_equation %[[j:.*]] : !modelica.int in {
// CHECK-NEXT:              %[[from:.*]] = modelica.constant #modelica<int 0>
// CHECK-NEXT:              %[[to:.*]] = modelica.constant #modelica<int 2>
// CHECK-NEXT:              %[[range:.*]] = modelica.range %[[from]] to %[[to]] {{.*}} -> tensor<3x!modelica.int>
// CHECK-NEXT:              modelica.yield %[[range]]
// CHECK-NEXT:          } do {
// CHECK-NEXT:              modelica.equation {
// CHECK-NEXT:                  %[[row:.*]] = modelica.constant #modelica<int 2>
// CHECK-NEXT:                  %[[b:.*]] = modelica.ref @b
// CHECK-NEXT:                  %[[bx:.*]] = modelica.subscript %[[b]][%[[row]], %[[j]]]
// CHECK-NEXT:                  %[[bp:.*]] = modelica.member %[[bx]], @p
// CHECK-NEXT:                  %[[bv:.*]] = modelica.member %[[bp]], @v
// CHECK-NEXT:                  %[[row:.*]] = modelica.constant #modelica<int 2>
// CHECK-NEXT:                  %[[a:.*]] = modelica.ref @a
// CHECK-NEXT:                  %[[ax:.*]] = modelica.subscript %[[a]][%[[row]], %[[j]]]
// CHECK-NEXT:                  %[[ap:.*]] = modelica.member %[[ax]], @p
// CHECK-NEXT:                  %[[av:.*]] = modelica.member %[[ap]], @v
// CHECK-NEXT:                  %[[LHS_SIDE:.*]] = modelica.equation_side %[[bv]]
// CHECK-NEXT:                  %[[RHS_SIDE:.*]] = modelica.equation_side %[[av]]
// CHECK-NEXT:                  modelica.equation_sides %[[LHS_SIDE]], %[[RHS_SIDE]]
// CHECK-NEXT:              }
// CHECK-NEXT:          }

// COM: Flow variables of the rows of the lower triangle spanning multiple
// COM: elements.
// CHECK-NEXT:          modelica.for_equation %[[j:.*]] : !modelica.int in {
// CHECK-NEXT:              %[[from:.*]] = modelica.constant #modelica<int 0>
// CHECK-NEXT:              %[[to:.*]] = modelica.constant #modelica<int 1>
// CHECK-NEXT:              %[[range:.*]] = modelica.range %[[from]] to %[[to]] {{.*}} -> tensor<2x!modelica.int>
// CHECK-NEXT:              modelica.yield %[[range]]
// CHECK-NEXT:          } do {
// CHECK-NEXT:              modelica.equation {
// CHECK-NEXT:                  %[[row:.*]] = modelica.constant #modelica<int 1>
// CHECK-NEXT:                  %[[a:.*]] = modelica.ref @a
// CHECK-NEXT:                  %[[ax:.*]] = modelica.subscript %[[a]][%[[row]], %[[j]]]
// CHECK-NEXT:                  %[[ap:.*]] = modelica.member %[[ax]], @p
// CHECK-NEXT:                  %[[ai:.*]] = modelica.member %[[ap]], @i
// CHECK-NEXT:                  %[[row2:.*]] = modelica.constant #modelica<int 1>
// CHECK-NEXT:                  %[[b:.*]] = modelica.ref @b
// CHECK-NEXT:                  %[[bx:.*]] = modelica.subscript %[[b]][%[[row2]], %[[j]]]
// CHECK-NEXT:                  %[[bp:.*]] = modelica.member %[[bx]], @p
// CHECK-NEXT:                  %[[bi:.*]] = modelica.member %[[bp]], @i
// CHECK-NEXT:                  %[[sum:.*]] = modelica.add %[[ai]], %[[bi]]
// CHECK-NEXT:                  %[[zero:.*]] = modelica.constant #modelica<real 0.000000e+00>
// CHECK-NEXT:                  %[[LHS_SIDE:.*]] = modelica.equation_side %[[sum]]
// CHECK-NEXT:                  %[[RHS_SIDE:.*]] = modelica.equation_side %[[zero]]
// CHECK-NEXT:                  modelica.equation_sides %[[LHS_SIDE]], %[[RHS_SIDE]]
// CHECK-NEXT:              }
// CHECK-NEXT:          }
// CHECK-NEXT:          modelica.for_equation %[[j:.*]] : !modelica.int in {
// CHECK-NEXT:              %[[from:.*]] = modelica.constant #modelica<int 0>
// CHECK-NEXT:              %[[to:.*]] = modelica.constant #modelica<int 2>
// CHECK-NEXT:              %[[range:.*]] = modelica.range %[[from]] to %[[to]] {{.*}} -> tensor<3x!modelica.int>
// CHECK-NEXT:              modelica.yield %[[range]]
// CHECK-NEXT:          } do {
// CHECK-NEXT:              modelica.equation {
// CHECK-NEXT:                  %[[row:.*]] = modelica.constant #modelica<int 2>
// CHECK-NEXT:                  %[[a:.*]] = modelica.ref @a
// CHECK-NEXT:                  %[[ax:.*]] = modelica.subscript %[[a]][%[[row]], %[[j]]]
// CHECK-NEXT:                  %[[ap:.*]] = modelica.member %[[ax]], @p
// CHECK-NEXT:                  %[[ai:.*]] = modelica.member %[[ap]], @i
// CHECK-NEXT:                  %[[row2:.*]] = modelica.constant #modelica<int 2>
// CHECK-NEXT:                  %[[b:.*]] = modelica.ref @b
// CHECK-NEXT:                  %[[bx:.*]] = modelica.subscript %[[b]][%[[row2]], %[[j]]]
// CHECK-NEXT:                  %[[bp:.*]] = modelica.member %[[bx]], @p
// CHECK-NEXT:                  %[[bi:.*]] = modelica.member %[[bp]], @i
// CHECK-NEXT:                  %[[sum:.*]] = modelica.add %[[ai]], %[[bi]]
// CHECK-NEXT:                  %[[zero:.*]] = modelica.constant #modelica<real 0.000000e+00>
// CHECK-NEXT:                  %[[LHS_SIDE:.*]] = modelica.equation_side %[[sum]]
// CHECK-NEXT:                  %[[RHS_SIDE:.*]] = modelica.equation_side %[[zero]]
// CHECK-NEXT:                  modelica.equation_sides %[[LHS_SIDE]], %[[RHS_SIDE]]
// CHECK-NEXT:              }
// CHECK-NEXT:          }

// COM: Unconnected flow variables of the upper triangle: a[1, 2:3] and a[2, 3],
// COM: then the first row of the lower triangle, then the same unconnected ones
// COM: for b.
// CHECK-NEXT:          modelica.for_equation %[[j:.*]] : !modelica.int in {
// CHECK-NEXT:              %[[from:.*]] = modelica.constant #modelica<int 1>
// CHECK-NEXT:              %[[to:.*]] = modelica.constant #modelica<int 2>
// CHECK-NEXT:              %[[range:.*]] = modelica.range %[[from]] to %[[to]] {{.*}} -> tensor<2x!modelica.int>
// CHECK-NEXT:              modelica.yield %[[range]]
// CHECK-NEXT:          } do {
// CHECK-NEXT:              modelica.equation {
// CHECK-NEXT:                  %[[zero:.*]] = modelica.constant #modelica<int 0>
// CHECK-NEXT:                  %[[x:.*]] = modelica.ref @a
// CHECK-NEXT:                  %[[xj:.*]] = modelica.subscript %[[x]][%[[zero]], %[[j]]]
// CHECK-NEXT:                  %[[p:.*]] = modelica.member %[[xj]], @p
// CHECK-NEXT:                  %[[i:.*]] = modelica.member %[[p]], @i
// CHECK-NEXT:                  %[[zero:.*]] = modelica.constant #modelica<real 0.000000e+00>
// CHECK-NEXT:                  %[[LHS_SIDE:.*]] = modelica.equation_side %[[i]]
// CHECK-NEXT:                  %[[RHS_SIDE:.*]] = modelica.equation_side %[[zero]]
// CHECK-NEXT:                  modelica.equation_sides %[[LHS_SIDE]], %[[RHS_SIDE]]
// CHECK-NEXT:              }
// CHECK-NEXT:          }
// CHECK-NEXT:          modelica.equation {
// CHECK-NEXT:              %[[one:.*]] = modelica.constant #modelica<int 1>
// CHECK-NEXT:              %[[two:.*]] = modelica.constant #modelica<int 2>
// CHECK-NEXT:              %[[x:.*]] = modelica.ref @a
// CHECK-NEXT:              %[[x12:.*]] = modelica.subscript %[[x]][%[[one]], %[[two]]]
// CHECK-NEXT:              %[[p:.*]] = modelica.member %[[x12]], @p
// CHECK-NEXT:              %[[i:.*]] = modelica.member %[[p]], @i
// CHECK-NEXT:              %[[zero:.*]] = modelica.constant #modelica<real 0.000000e+00>
// CHECK-NEXT:              %[[LHS_SIDE:.*]] = modelica.equation_side %[[i]]
// CHECK-NEXT:              %[[RHS_SIDE:.*]] = modelica.equation_side %[[zero]]
// CHECK-NEXT:              modelica.equation_sides %[[LHS_SIDE]], %[[RHS_SIDE]]
// CHECK-NEXT:          }
// CHECK-NEXT:          modelica.equation {
// CHECK-NEXT:              %[[zero1:.*]] = modelica.constant #modelica<int 0>
// CHECK-NEXT:              %[[zero2:.*]] = modelica.constant #modelica<int 0>
// CHECK-NEXT:              %[[a:.*]] = modelica.ref @a
// CHECK-NEXT:              %[[ax:.*]] = modelica.subscript %[[a]][%[[zero1]], %[[zero2]]]
// CHECK-NEXT:              %[[ap:.*]] = modelica.member %[[ax]], @p
// CHECK-NEXT:              %[[ai:.*]] = modelica.member %[[ap]], @i
// CHECK-NEXT:              %[[zero3:.*]] = modelica.constant #modelica<int 0>
// CHECK-NEXT:              %[[zero4:.*]] = modelica.constant #modelica<int 0>
// CHECK-NEXT:              %[[b:.*]] = modelica.ref @b
// CHECK-NEXT:              %[[bx:.*]] = modelica.subscript %[[b]][%[[zero3]], %[[zero4]]]
// CHECK-NEXT:              %[[bp:.*]] = modelica.member %[[bx]], @p
// CHECK-NEXT:              %[[bi:.*]] = modelica.member %[[bp]], @i
// CHECK-NEXT:              %[[sum:.*]] = modelica.add %[[ai]], %[[bi]]
// CHECK-NEXT:              %[[zero:.*]] = modelica.constant #modelica<real 0.000000e+00>
// CHECK-NEXT:              %[[LHS_SIDE:.*]] = modelica.equation_side %[[sum]]
// CHECK-NEXT:              %[[RHS_SIDE:.*]] = modelica.equation_side %[[zero]]
// CHECK-NEXT:              modelica.equation_sides %[[LHS_SIDE]], %[[RHS_SIDE]]
// CHECK-NEXT:          }
// CHECK-NEXT:          modelica.for_equation %[[j:.*]] : !modelica.int in {
// CHECK-NEXT:              %[[from:.*]] = modelica.constant #modelica<int 1>
// CHECK-NEXT:              %[[to:.*]] = modelica.constant #modelica<int 2>
// CHECK-NEXT:              %[[range:.*]] = modelica.range %[[from]] to %[[to]] {{.*}} -> tensor<2x!modelica.int>
// CHECK-NEXT:              modelica.yield %[[range]]
// CHECK-NEXT:          } do {
// CHECK-NEXT:              modelica.equation {
// CHECK-NEXT:                  %[[zero:.*]] = modelica.constant #modelica<int 0>
// CHECK-NEXT:                  %[[x:.*]] = modelica.ref @b
// CHECK-NEXT:                  %[[xj:.*]] = modelica.subscript %[[x]][%[[zero]], %[[j]]]
// CHECK-NEXT:                  %[[p:.*]] = modelica.member %[[xj]], @p
// CHECK-NEXT:                  %[[i:.*]] = modelica.member %[[p]], @i
// CHECK-NEXT:                  %[[zero:.*]] = modelica.constant #modelica<real 0.000000e+00>
// CHECK-NEXT:                  %[[LHS_SIDE:.*]] = modelica.equation_side %[[i]]
// CHECK-NEXT:                  %[[RHS_SIDE:.*]] = modelica.equation_side %[[zero]]
// CHECK-NEXT:                  modelica.equation_sides %[[LHS_SIDE]], %[[RHS_SIDE]]
// CHECK-NEXT:              }
// CHECK-NEXT:          }
// CHECK-NEXT:          modelica.equation {
// CHECK-NEXT:              %[[one:.*]] = modelica.constant #modelica<int 1>
// CHECK-NEXT:              %[[two:.*]] = modelica.constant #modelica<int 2>
// CHECK-NEXT:              %[[x:.*]] = modelica.ref @b
// CHECK-NEXT:              %[[x12:.*]] = modelica.subscript %[[x]][%[[one]], %[[two]]]
// CHECK-NEXT:              %[[p:.*]] = modelica.member %[[x12]], @p
// CHECK-NEXT:              %[[i:.*]] = modelica.member %[[p]], @i
// CHECK-NEXT:              %[[zero:.*]] = modelica.constant #modelica<real 0.000000e+00>
// CHECK-NEXT:              %[[LHS_SIDE:.*]] = modelica.equation_side %[[i]]
// CHECK-NEXT:              %[[RHS_SIDE:.*]] = modelica.equation_side %[[zero]]
// CHECK-NEXT:              modelica.equation_sides %[[LHS_SIDE]], %[[RHS_SIDE]]
// CHECK-NEXT:          }
// CHECK-NEXT:      }

module {
  modelica.model @Triangular {
    modelica.instance @a : tensor<3x3x!modelica.object<@C>> {
      modelica.instance connector @p : !modelica.object<@Pin> {
        modelica.variable @v : !modelica.real
        modelica.variable flow @i : !modelica.real
      }
    }
    modelica.instance @b : tensor<3x3x!modelica.object<@C>> {
      modelica.instance connector @p : !modelica.object<@Pin> {
        modelica.variable @v : !modelica.real
        modelica.variable flow @i : !modelica.real
      }
    }
    modelica.equations {
      modelica.for_equation %arg0 : !modelica.int in {
        %0 = modelica.constant #modelica<int 0> : !modelica.int
        %1 = modelica.constant #modelica<int 2> : !modelica.int
        %2 = modelica.range %0 to %1 : (!modelica.int, !modelica.int) -> tensor<3x!modelica.int>
        modelica.yield %2 : tensor<3x!modelica.int>
      } do {
        modelica.for_equation %arg1 : !modelica.int in {
          %0 = modelica.constant #modelica<int 0> : !modelica.int
          %1 = modelica.range %0 to %arg0 : (!modelica.int, !modelica.int) -> tensor<?x!modelica.int>
          modelica.yield %1 : tensor<?x!modelica.int>
        } do {
          modelica.connect {
            %0 = modelica.ref @a : tensor<3x3x!modelica.object<@C>>
            %1 = modelica.subscript %0[%arg0, %arg1] : (tensor<3x3x!modelica.object<@C>>, !modelica.int, !modelica.int) -> !modelica.object<@C>
            %2 = modelica.member %1, @p : (!modelica.object<@C>) -> !modelica.object<@Pin>
            %3 = modelica.ref @b : tensor<3x3x!modelica.object<@C>>
            %4 = modelica.subscript %3[%arg0, %arg1] : (tensor<3x3x!modelica.object<@C>>, !modelica.int, !modelica.int) -> !modelica.object<@C>
            %5 = modelica.member %4, @p : (!modelica.object<@C>) -> !modelica.object<@Pin>
            modelica.yield %2, %5 : !modelica.object<@Pin>, !modelica.object<@Pin>
          }
        }
      }
    }
  }
}
