// RUN: marco-opt %s --modelica-connection-expansion | FileCheck %s

// COM: Array connected to itself at shifted indices: all its elements belong to
// COM: the same connection set, whose flow variables are summed by one term per
// COM: element, with a balanced tree of additions.
// COM:
// COM: connector Pin
// COM:   Real v;
// COM:   flow Real i;
// COM: end Pin;
// COM: model C
// COM:   Pin x[5];
// COM: end C;
// COM: model SelfChain
// COM:   C c;
// COM: equation
// COM:   for k in 1:4 loop
// COM:     connect(c.x[k], c.x[k + 1]);
// COM:   end for;
// COM: end SelfChain;

// CHECK-NOT:   modelica.connect
// CHECK:           modelica.equations {
// CHECK-NEXT:      }
// CHECK-NEXT:      modelica.equations {

// COM: Potential variables, all equal to the one of the first element.
// CHECK-NEXT:          modelica.for_equation %[[k:.*]] : !modelica.int in {
// CHECK-NEXT:              %[[from:.*]] = modelica.constant #modelica<int 1>
// CHECK-NEXT:              %[[to:.*]] = modelica.constant #modelica<int 4>
// CHECK-NEXT:              %[[range:.*]] = modelica.range %[[from]] to %[[to]] {{.*}} -> tensor<4x!modelica.int>
// CHECK-NEXT:              modelica.yield %[[range]]
// CHECK-NEXT:          } do {
// CHECK-NEXT:              modelica.equation {
// CHECK-NEXT:                  %[[c:.*]] = modelica.ref @c
// CHECK-NEXT:                  %[[x:.*]] = modelica.member %[[c]], @x
// CHECK-NEXT:                  %[[pin:.*]] = modelica.subscript %[[x]][%[[k]]]
// CHECK-NEXT:                  %[[v:.*]] = modelica.member %[[pin]], @v
// CHECK-NEXT:                  %[[first:.*]] = modelica.constant #modelica<int 0>
// CHECK-NEXT:                  %[[c:.*]] = modelica.ref @c
// CHECK-NEXT:                  %[[x:.*]] = modelica.member %[[c]], @x
// CHECK-NEXT:                  %[[firstPin:.*]] = modelica.subscript %[[x]][%[[first]]]
// CHECK-NEXT:                  %[[firstV:.*]] = modelica.member %[[firstPin]], @v
// CHECK-NEXT:                  %[[LHS_SIDE:.*]] = modelica.equation_side %[[v]]
// CHECK-NEXT:                  %[[RHS_SIDE:.*]] = modelica.equation_side %[[firstV]]
// CHECK-NEXT:                  modelica.equation_sides %[[LHS_SIDE]], %[[RHS_SIDE]]
// CHECK-NEXT:              }
// CHECK-NEXT:          }

// COM: Flow variables.
// CHECK-NEXT:          modelica.equation {
// CHECK-NEXT:              %[[index0:.*]] = modelica.constant #modelica<int 0>
// CHECK-NEXT:              %[[c0:.*]] = modelica.ref @c
// CHECK-NEXT:              %[[x0:.*]] = modelica.member %[[c0]], @x
// CHECK-NEXT:              %[[pin0:.*]] = modelica.subscript %[[x0]][%[[index0]]]
// CHECK-NEXT:              %[[i0:.*]] = modelica.member %[[pin0]], @i
// CHECK-NEXT:              %[[index1:.*]] = modelica.constant #modelica<int 1>
// CHECK-NEXT:              %[[c1:.*]] = modelica.ref @c
// CHECK-NEXT:              %[[x1:.*]] = modelica.member %[[c1]], @x
// CHECK-NEXT:              %[[pin1:.*]] = modelica.subscript %[[x1]][%[[index1]]]
// CHECK-NEXT:              %[[i1:.*]] = modelica.member %[[pin1]], @i
// CHECK-NEXT:              %[[index2:.*]] = modelica.constant #modelica<int 2>
// CHECK-NEXT:              %[[c2:.*]] = modelica.ref @c
// CHECK-NEXT:              %[[x2:.*]] = modelica.member %[[c2]], @x
// CHECK-NEXT:              %[[pin2:.*]] = modelica.subscript %[[x2]][%[[index2]]]
// CHECK-NEXT:              %[[i2:.*]] = modelica.member %[[pin2]], @i
// CHECK-NEXT:              %[[index3:.*]] = modelica.constant #modelica<int 3>
// CHECK-NEXT:              %[[c3:.*]] = modelica.ref @c
// CHECK-NEXT:              %[[x3:.*]] = modelica.member %[[c3]], @x
// CHECK-NEXT:              %[[pin3:.*]] = modelica.subscript %[[x3]][%[[index3]]]
// CHECK-NEXT:              %[[i3:.*]] = modelica.member %[[pin3]], @i
// CHECK-NEXT:              %[[index4:.*]] = modelica.constant #modelica<int 4>
// CHECK-NEXT:              %[[c4:.*]] = modelica.ref @c
// CHECK-NEXT:              %[[x4:.*]] = modelica.member %[[c4]], @x
// CHECK-NEXT:              %[[pin4:.*]] = modelica.subscript %[[x4]][%[[index4]]]
// CHECK-NEXT:              %[[i4:.*]] = modelica.member %[[pin4]], @i
// CHECK-NEXT:              %[[sum01:.*]] = modelica.add %[[i0]], %[[i1]]
// CHECK-NEXT:              %[[sum23:.*]] = modelica.add %[[i2]], %[[i3]]
// CHECK-NEXT:              %[[sum03:.*]] = modelica.add %[[sum01]], %[[sum23]]
// CHECK-NEXT:              %[[sum:.*]] = modelica.add %[[sum03]], %[[i4]]
// CHECK-NEXT:              %[[zero:.*]] = modelica.constant #modelica<real 0.000000e+00>
// CHECK-NEXT:              %[[LHS_SIDE:.*]] = modelica.equation_side %[[sum]]
// CHECK-NEXT:              %[[RHS_SIDE:.*]] = modelica.equation_side %[[zero]]
// CHECK-NEXT:              modelica.equation_sides %[[LHS_SIDE]], %[[RHS_SIDE]]
// CHECK-NEXT:          }
// CHECK-NEXT:      }

module {
  modelica.model @SelfChain {
    modelica.instance @c : !modelica.object<@C> {
      modelica.instance connector @x : tensor<5x!modelica.object<@Pin>> {
        modelica.variable @v : !modelica.real
        modelica.variable flow @i : !modelica.real
      }
    }
    modelica.equations {
      modelica.for_equation %arg0 : !modelica.int in {
        %0 = modelica.constant #modelica<int 0> : !modelica.int
        %1 = modelica.constant #modelica<int 3> : !modelica.int
        %2 = modelica.range %0 to %1 : (!modelica.int, !modelica.int) -> tensor<4x!modelica.int>
        modelica.yield %2 : tensor<4x!modelica.int>
      } do {
        modelica.connect {
          %0 = modelica.ref @c : !modelica.object<@C>
          %1 = modelica.member %0, @x : (!modelica.object<@C>) -> tensor<5x!modelica.object<@Pin>>
          %2 = modelica.subscript %1[%arg0] : (tensor<5x!modelica.object<@Pin>>, !modelica.int) -> !modelica.object<@Pin>
          %3 = modelica.ref @c : !modelica.object<@C>
          %4 = modelica.member %3, @x : (!modelica.object<@C>) -> tensor<5x!modelica.object<@Pin>>
          %5 = modelica.constant #modelica<int 1> : !modelica.int
          %6 = modelica.add %arg0, %5 : (!modelica.int, !modelica.int) -> !modelica.int
          %7 = modelica.subscript %4[%6] : (tensor<5x!modelica.object<@Pin>>, !modelica.int) -> !modelica.object<@Pin>
          modelica.yield %2, %7 : !modelica.object<@Pin>, !modelica.object<@Pin>
        }
      }
    }
  }
}
